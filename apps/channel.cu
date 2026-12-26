#include <diffibm/three/solver.cuh>
#include "three/forest.cuh"
#include "number.hpp"
#include "channel_stress.cuh"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace diffibm::three;
namespace {
// Scale the Lee-Moser nominal 180 case to a unit box. Keep the measured
// friction Reynolds number. Our periodic directions are shorter (4 delta).
constexpr double half=.25,ut=.05,ret=182.088,nu=ut*half/ret;
constexpr double drive=ut*ut/half;
mesh::Geometry plates() {
    mesh::Geometry m;
    for(double y:{.25,.75}) {
        unsigned v=m.positions.size();
        for(int j=0;j<4;j++) m.positions.push_back({double(j%2),y,double(j/2)});
        m.triangles.push_back({v,v+1,v+2});
        m.triangles.push_back({v+1,v+3,v+2});
    }
    return m;
}
__global__ void geometry(Grid g,double eps,Boundary<double>* band) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    double y=g.cells[k/nodes].node(k%nodes).y-.5;
    Boundary<double> b{};
    b.normal.y=y<0 ? 1 : -1;
    band[k]=moments(b,half-fabs(y),eps);
}
void wall(Grid g,const Frame*,double eps,const int*,double,Boundary<double>* b) {
    geometry<<<blocks(g.count*nodes),threads>>>(g,eps,b);
}

// A disturbed sixth-power profile, inspired by ExaDG. Use periodic
// Fourier modes in place of rank-dependent random perturbations.
// The wall-normal disturbance is paired with a spanwise derivative of
// a streamfunction. The other two perturbations have zero divergence.
__global__ void inflow(Grid g,Point* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    auto p=g.cells[k/nodes].node(k%nodes);
    double y=(p.y-.5)/half,x=2*pi*p.x,z=2*pi*p.z;
    double b=1-y*y*y*y*y*y;
    double a=1-y*y;
    if(fabs(y)>1.3) { u[k]={}; return; }
    Point v{b*(18.3+2*sin(6*z)+sin(3*z+.55)+.5*cos(9*z+.27)),0,
            b*(1.8*sin(3*x)+.55*cos(4*x+.43))};
    for(int j=0;j<6;j++) {
        double phase=(j%4+1)*x+(j+2)*z+2.3*j;
        double hz=(j+2)*2*pi;
        double factor=.65*(1+.3*cos(1.6*j));
        v.y+=factor*a*a*cos(phase);
        v.z+=factor*4*y*a*sin(phase)/(half*hz);
    }
    u[k]=v*ut;
}
void initial(Grid g,const Options&,Point* u) {
    inflow<<<blocks(g.count*nodes),threads>>>(g,u);
}

struct Moments {
    double area,u,v,w,uu,vv,ww,uv;
};
// Integrate a plane through each leaf at fixed y. Each end trace has
// half the weight so both sides of a nonmatching face participate.
// Reflect the top half with the correct parity of v and uv.
__global__ void planes(Grid g,const Point* field,int n,Moments* sums) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    auto cell=g.cells[c];
    int start=__double2int_rn(2*n*cell.lo.y);
    int span=__double2int_rn(2*n*cell.h);
    for(int s=0;s<=span;s++) {
        int t=start+s,idx=n/2-abs(t-n);
        if(idx<0) continue;
        double y=double(s)/span;
        double weightY=(s==0 || s==span) ? .5 : 1.;
        double odd=t<n ? 1. : t>n ? -1. : 0.;
        Moments m{};
        for(int i=0;i<9;i++) {
            Point v{};
            for(int j=0;j<3;j++)
                v=v+field[nodes*c+node(1,j,i%3,i/3)]*basis(j,y);
            v=v*(1./ut);
            double w=cell.h*cell.h*weight(i%3)*weight(i/3)*weightY;
            m.area+=w;
            m.u+=w*v.x; m.v+=w*odd*v.y; m.w+=w*v.z;
            m.uu+=w*v.x*v.x; m.vv+=w*v.y*v.y; m.ww+=w*v.z*v.z;
            m.uv+=w*odd*v.x*v.y;
        }
        auto& a=sums[idx];
        atomicAdd(&a.area,m.area);
        atomicAdd(&a.u,m.u); atomicAdd(&a.v,m.v); atomicAdd(&a.w,m.w);
        atomicAdd(&a.uu,m.uu); atomicAdd(&a.vv,m.vv); atomicAdd(&a.ww,m.ww);
        atomicAdd(&a.uv,m.uv);
    }
}
__global__ void normalize(int n,Moments* sums) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto& a=sums[i];
    double w=1/a.area;
    a.u*=w; a.v*=w; a.w*=w;
    a.uu*=w; a.vv*=w; a.ww*=w; a.uv*=w;
}

struct Run {
    int roots=8,level=3,layers=2,steps=40,sample=5,report=20;
    double dt=.001;
    const char* history=nullptr;
    bool cache=true,wallModel=false,profile=false;
};
void run(const Run& r) {
    if(r.roots<2 || r.roots>128 || r.level<2 || r.level>7 || r.layers<1 ||
       r.steps<=0 || r.sample<=0 || r.report<=0 || r.steps%r.report || r.report%r.sample)
        throw std::invalid_argument("require complete sampling and report windows, positive size and layers");
    if(r.wallModel && !r.cache)
        throw std::invalid_argument("the channel stress model requires stationary wall metadata");
    int n=r.roots<<(r.level-1);
    if(n<24 || n%4) throw std::invalid_argument("require finest resolution >=24 and divisible by 4");
    Options o;
    o.grid={r.roots,r.level,unsigned(r.layers)};
    o.dt=r.dt;
    o.viscosity=nu;
    o.drive.x=drive;
    o.adaptEvery=0;
    o.stationaryBoundary=r.cache;
    Forest forest(o.grid);
    surface::SurfaceData shape;
    shape.build(plates(),{},false);
    forest.update(shape.view());
    channel_model::PlaneStress<double> model;
    WallLauncher<double> closure;
    if(r.wallModel) closure=std::ref(model);
    WallProfile<double> profile;
    if(r.profile) profile=model.reconstruction();
    Flow flow(o,forest.mesh(),initial,wall,closure,profile);
    if(r.wallModel && !r.profile) model.setup(flow.grid(),n);
    auto g=flow.grid();
    if(!g.mortarCount) throw std::runtime_error("expected a locally refined mesh");
    int bins=n/2+1;
    gpu::DeviceArray<Moments> sums(bins);
    std::ofstream file;
    if(r.history) {
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(r.history);
        file<<"step,t,t_outer,leaves,n,samples,y_delta,y_plus,u,v,w,uu,vv,ww,uv,load_ratio,bulk_plus,sgs,flux_div\n";
        file<<std::setprecision(15);
    }
    flow.sampleLoad();
    std::cout<<std::unitbuf<<std::setprecision(10)<<"Re_tau="<<ret<<" nu="<<nu<<" drive="<<drive
             <<" first_y_plus="<<ret/(2*n*half)<<" leaves="<<g.count<<" mortars="<<g.mortarCount
             <<" cache="<<r.cache<<" wall_model="<<r.wallModel<<" profile="<<r.profile<<" dt="<<r.dt<<'\n';
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    for(int window=0;window<r.steps/r.report;window++) {
        sums.fillBytes(0);
        for(int j=0;j<r.report/r.sample;j++) {
            flow.advance(r.sample);
            planes<<<blocks(g.count),threads>>>(g,flow.velocity(),n,sums.data());
        }
        normalize<<<blocks(bins),threads>>>(bins,sums.data());
        gpu::check(cudaGetLastError(),"LES statistics");
        Load load;
        gpu::check(cudaMemcpy(&load,flow.sampleLoad(),sizeof(load),cudaMemcpyDeviceToHost),"channel load");
        auto a=flow.report();
        auto profile=sums.download();
        double drag=load.force.x.v/(2*ut*ut),bulk=load.fluidMomentum.x.v/(2*half*ut);
        auto elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        double outer=a.time*ut/half;
        std::cout<<"step="<<a.step<<" t_outer="<<outer<<" bulk_plus="<<bulk<<" centre="<<profile.back().u
                 <<" load_ratio="<<drag<<" sgs="<<a.subgridLoss<<" max="<<a.maxSpeed
                 <<" CFL="<<a.courant<<" flux_div="<<a.fluxDivergence<<" failures="<<a.pressure.failures
                 <<" it="<<double(a.pressure.iterations)/a.pressure.calls<<" ms="<<elapsed/a.step<<'\n';
        if(!load.valid || !a.finite || a.pressure.failures || a.fluxDivergence>1e-7 ||
           a.maxSpeed>4 || a.subgridLoss<=0) throw std::runtime_error("invalid channel trajectory");
        for(int i=0;i<bins;i++) {
            auto m=profile[i];
            int samples=r.report/r.sample;
            int sides=(i==bins-1 ? 1 : 2);
            if(!std::isfinite(m.u+m.v+m.w+m.uu+m.vv+m.ww+m.uv) ||
               std::abs(m.area/(sides*samples)-1)>1e-8)
                throw std::runtime_error("invalid plane quadrature");
            double y=double(i)/(bins-1);
            if(r.history) file<<a.step<<','<<a.time<<','<<outer<<','<<g.count<<','<<n<<','<<samples
                <<','<<y<<','<<ret*y<<','<<m.u<<','<<m.v<<','<<m.w
                <<','<<m.uu<<','<<m.vv<<','<<m.ww<<','<<m.uv<<','<<drag<<','<<bulk
                <<','<<a.subgridLoss<<','<<a.fluxDivergence<<'\n';
        }
        if(r.history) file.flush();
    }
}
}

int main(int argc,char** argv) try {
    Run r;
    for(int i=1;i<argc;i++) {
        std::string_view k=argv[i];
        if(k=="--help") {
            std::cout<<"diffibm_channel [--roots N --level L --layers K --dt DT --steps K]\n"
                       "  [--sample-every S --report-every R --history FILE --no-cache] [--wall-model|--wall-profile]\n";
            return 0;
        }
        if(k=="--wall-profile") { r.profile=r.wallModel=true; continue; }
        if(k=="--wall-model") { r.wallModel=true; continue; }
        if(k=="--no-cache") { r.cache=false; continue; }
        if(++i==argc) throw std::invalid_argument("missing argument");
        if(k=="--history") r.history=argv[i];
        else if(k=="--dt") r.dt=cli::number<double>(argv[i]);
        else if(k=="--roots") r.roots=cli::number<int>(argv[i]);
        else if(k=="--level") r.level=cli::number<int>(argv[i]);
        else if(k=="--layers") r.layers=cli::number<int>(argv[i]);
        else if(k=="--steps") r.steps=cli::number<int>(argv[i]);
        else if(k=="--sample-every") r.sample=cli::number<int>(argv[i]);
        else if(k=="--report-every") r.report=cli::number<int>(argv[i]);
        else throw std::invalid_argument("unknown argument, see --help");
    }
    run(r);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"DiffIBM channel: "<<e.what()<<'\n';
    return 1;
}
