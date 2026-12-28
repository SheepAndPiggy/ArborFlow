#include <arborflow/three/solver.cuh>
#include "three/channel.cuh"
#include "three/forest.cuh"
#include "check.hpp"
#include <complex>
#include <iomanip>

using namespace arborflow::three;
namespace {
constexpr double nu=.002,delta=.08,omega=2*nu/(delta*delta),half=.25;
__global__ void sineProfile(Grid g,Point* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    double d=(g.cells[k/nodes].node(k%nodes).y-.5)/delta,a=half/delta;
    // Imaginary part of cosh((1+i)d)/cosh((1+i)a) at t=0.
    double c=cosh(a)*cos(a),s=sinh(a)*sin(a);
    u[k]={(sinh(d)*sin(d)*c-cosh(d)*cos(d)*s)/(c*c+s*s),0,0};
}
void initial(Grid g,const Options&,Point* u) {
    sineProfile<<<blocks(g.count*nodes),threads>>>(g,u);
}
__global__ void oscillate(int n,const int* step,double dt,Boundary<double>* band) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) band[i].wall.x=sin(omega*dt*(*step));
}
void wall(Grid g,const Frame* frame,double eps,const int* step,double dt,Boundary<double>* band) {
    stationaryPlates(g,frame,eps,step,dt,band);
    oscillate<<<blocks(g.count*nodes),threads>>>(g.count*nodes,step,dt,band);
}
struct Errors { double velocity,shear,load,total; };
Errors study(int roots,int steps,double dt,bool cache=true,double gap=1) {
    require(roots>=6 && roots<=32 && steps>0 && dt>0,"oscillating channel configuration");
    Options o;
    o.grid={roots,3,2};
    o.viscosity=nu;
    o.fixedMask=cache;
    o.probeGap=gap;
    o.dt=dt;
    surface::SurfaceData body;
    body.build(channelPlates(),{},false);
    Forest tree(o.grid);
    tree.update(body.view());
    Flow flow(o,tree.mesh(),initial,wall);
    require(steps>=2 && !(steps%2),"even step count for both load windows");
    Load start;
    gpu::check(cudaMemcpy(&start,flow.sampleLoad(),sizeof(start),cudaMemcpyDeviceToHost),"initial momentum");
    flow.advance(steps/2);
    flow.sampleLoad();
    flow.advance(steps/2);
    Load force;
    gpu::check(cudaMemcpy(&force,flow.sampleLoad(),sizeof(Load),cudaMemcpyDeviceToHost),"oscillatory load");
    auto r=flow.report();
    require(r.finite && !r.pressure.failures && r.fluxDivergence<1e-7 && r.mortars &&
            force.valid && r.maxEddy<1e-14,"oscillatory trajectory");
    auto g=flow.grid();
    gpu::DeviceArray<WallSample<double>> samples(nodes*g.count);
    flow.wallShear(samples.data());
    auto tau=samples.download();
    std::vector<Point> v(nodes*g.count);
    std::vector<Cell> cells(g.count);
    gpu::check(cudaMemcpy(v.data(),flow.velocity(),sizeof(Point)*v.size(),cudaMemcpyDeviceToHost),"audit velocity");
    gpu::check(cudaMemcpy(cells.data(),g.cells,sizeof(Cell)*cells.size(),cudaMemcpyDeviceToHost),"audit grid");

    // Independent complex-valued reference at the end and over the
    // whole sample interval. Normalize by amplitudes, also at zero crossings.
    using C=std::complex<double>;
    C k(1/delta,1/delta),phase=std::polar(1.,omega*r.time);
    C stress=-nu*k*std::tanh(k*half);
    double exactTau=std::imag(phase*stress);
    auto late=std::polar(1.,omega*r.time/2);
    double exactForce=2*std::imag(stress*(phase-late)/C(0,omega*force.interval));
    double exactTotal=2*std::imag(stress*(phase-1.)/C(0,omega*r.time));
    double total=(start.fluidMomentum.x.v-force.fluidMomentum.x.v)/r.time;
    double initialError=std::abs(total-exactTotal)/(2*std::abs(stress));
    double ev=0,es=0,area=0,ns=0,full=0;
    for(int c=0;c<g.count;c++) {
        auto cell=cells[c];
        if(fabs(cell.node(13).y-.5)>half) continue;
        for(int j=0;j<nodes;j++) {
            int i=nodes*c+j;
            double y=cell.node(j).y-.5;
            double exact=std::imag(phase*std::cosh(k*y)/std::cosh(k*half));
            double massJ=mass(j)*cell.h*cell.h*cell.h;
            double e=massJ*std::pow(v[i].x-exact,2);
            full+=e;
            if(half-fabs(y)>=r.minH-1.e-12) continue;
            ev+=e; area+=massJ;
            if(tau[i].valid) {
                es+=std::pow(tau[i].shear.x-exactTau,2);
                ++ns;
            }
        }
    }
    Errors e{sqrt(ev/area),sqrt(es/ns)/std::abs(stress),
             std::abs(force.force.x.v-exactForce)/(2*std::abs(stress)),initialError};
    std::cout<<"n="<<4*roots<<" gap="<<gap<<" cache="<<cache<<" leaves="<<g.count<<" steps="<<steps<<" time="<<r.time
             <<" phase="<<omega*r.time<<" full="<<sqrt(full/.5)<<" strip="<<e.velocity
             <<" shear="<<e.shear<<" force="<<force.force.x.v<<" exact="<<exactForce
             <<" late_error="<<e.load<<" total_error="<<e.total<<" flux_div="<<r.fluxDivergence<<'\n';
    require(ns>0 && std::isfinite(e.shear+e.velocity+e.load+e.total),"oscillating plate samples");
    return e;
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(10);
    require(argc==1 || argc==4 || argc==5,"usage: test_3d_oscillating [roots steps dt [probe-gap]]");
    if(argc!=1) study(std::stoi(argv[1]),std::stoi(argv[2]),std::stod(argv[3]),true,
                      argc==5 ? std::stod(argv[4]) : 1.);
    else {
        auto baseline=study(6,32,.00025,false);
        auto a=study(6,32,.00025);
        closeTo(a.velocity,baseline.velocity,1.e-12,"fixed mask velocity");
        closeTo(a.shear,baseline.shear,1.e-12,"fixed mask shear");
        closeTo(a.load,baseline.load,1.e-10,"fixed mask load");
        auto b=study(12,32,.00025);
        require(b.velocity<.2*a.velocity && b.shear<.25*a.shear && b.load<.01,
                "oscillating wall refinement");
        auto wide=study(12,32,.00025,true,2);
        require(b.velocity<.5*wide.velocity && b.shear<.5*wide.shear &&
                b.load<.5*wide.load && b.total<.5*wide.total,"oscillating probe placement");
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
