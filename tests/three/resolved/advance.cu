#include "three/resolved/solver.cuh"
#include "check.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <random>
#include <vector>

using namespace arborflow::three;
using namespace arborflow::three::resolved;
using arborflow::Dual;
namespace {
constexpr double viscosity=.005;
// Manufactured solution from two curls. All velocity components,
// tangential transports and the normal pressure derivative are active.
struct Exact {
    Point velocity,forcing;
};
__device__ Exact manufactured(Point p,double time) {
    double sx=sin(p.x),cx=cos(p.x),sz=sin(p.z),cz=cos(p.z),y=p.y;
    double f=y*y*(2-y)*(2-y),d=4*y*(2-y)*(1-y),dd=8-24*y+12*y*y,ddd=24*(y-1);
    double a=.2*cos(3*time),da=-.6*sin(3*time),b=.125*sin(1+2*time);
    Point v{d*sx*cz,-2*f*cx*cz,d*cx*sz};
    Point dx{d*cx*cz,2*f*sx*cz,-d*sx*sz};
    Point dy{dd*sx*cz,-2*d*cx*cz,dd*cx*sz};
    Point dz{-d*sx*sz,2*f*cx*sz,d*cx*cz};
    Point lap=Point{ddd*sx*cz,-2*dd*cx*cz,ddd*cx*sz}-v*2.;
    Point gradP{cx*sz*(y-1),sx*sz,sx*cz*(y-1)};
    auto transport=dx*v.x+dy*v.y+dz*v.z;
    return {v*a,v*da+transport*(a*a)+gradP*b-lap*(a*viscosity)};
}
enum class Mode { Steady, Temporal, Spatial };
template<Mode mode,bool initial>
__global__ void exact(Mesh m,double t,Point* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*m.links.count)return;
    auto x=m.layer(k/nodes).point(k/nodes,k%nodes);
    if constexpr(mode==Mode::Spatial) {
        auto s=manufactured(x,t);
        if constexpr(initial) u[k]=s.velocity;
        else u[k]=u[k]+s.forcing;
    } else {
        double y=x.y*(2.-x.y),a=mode==Mode::Steady ? 1. : sin(11*t+.3);
        if constexpr(initial) u[k]={a*y,0.,.4*a*y};
        else {
            double acc=11*cos(11*t+.3)*y+2*viscosity*a;
            u[k]=u[k]+Point{acc,0.,.4*acc};
        }
    }
}
template<Mode mode> void add(Mesh m,double t,Point* a) {
    exact<mode,false><<<blocks(m.links.count*nodes),threads>>>(m,t,a);
}
template<class T> std::vector<T> read(const T* p,int n) {
    std::vector<T> v(n);
    gpu::check(cudaMemcpy(v.data(),p,v.size()*sizeof(T),cudaMemcpyDeviceToHost),"test data");
    return v;
}
struct Errors {double u,p,tau;};
template<Mode mode>
Errors test(Layout l,int steps,double duration) {
    Physics<double> phys{viscosity,0.,{},duration/steps,add<mode>};
    if constexpr(mode==Mode::Steady) {
        phys.drive={2*viscosity,0,.8*viscosity};
        phys.source=nullptr;
        phys.cw=.5; // pure shear must not generate an eddy viscosity
    }
    Solver<double> flow(l,phys);
    auto m=flow.mesh();
    int n=l.count(),total=nodes*n;
    gpu::DeviceArray<Point> seed(total);
    exact<mode,true><<<blocks(total),threads>>>(m,0.,seed.data());
    flow.initialize(seed.data());
    flow.advance(steps);
    auto layers=read(m.layers,l.layers());
    auto v=read(flow.velocity(),total);
    auto q=read(flow.impulse(),n);
    auto stress=read(flow.stress(),total);
    long double du=0,norm=0,dp=0,pnorm=0,dtau=0,tnorm=0;
    double a=mode==Mode::Spatial ? .2*cos(3*duration) : mode==Mode::Steady ? 1. : sin(11*duration+.3);
    double amp=.125*sin(1+2*(duration-.5*phys.dt));
    for(int c=0;c<n;c++) {
        auto cell=layers[m.layerIndex(c)];
        for(int j=0;j<nodes;j++) {
            int k=c*nodes+j;
            auto x=cell.point(c,j);
            double sx=sin(x.x),cx=cos(x.x),sz=sin(x.z),cz=cos(x.z),y=x.y*(2.-x.y);
            Point truth=mode==Mode::Spatial ?
                Point{4*y*(1-x.y)*sx*cz,-2*y*y*cx*cz,4*y*(1-x.y)*cx*sz} :
                Point{y,0.,.4*y};
            for(int i=0;i<3;i++) {
                if(cell.fixed(j))closeTo(v[k][i],0.,0.,"plate velocity");
                du+=mass(j)*cell.volume*std::pow(v[k][i]-a*truth[i],2);
                norm+=mass(j)*cell.volume*std::pow(a*truth[i],2);
            }
            if(mode==Mode::Spatial) {
                double ph=0;
                for(int b=0;b<8;b++) {
                    double w=1;
                    for(int d=0;d<3;d++) if(b&(1<<d))w*=rt3*(coordinate(j,d)-1.);
                    ph+=w*q[c].v[b];
                }
                ph*=1.5/phys.dt;
                double p=amp*(x.y-1)*sx*sz;
                dp+=mass(j)*cell.volume*std::pow(ph-p,2);
                pnorm+=mass(j)*cell.volume*p*p;
            }
            if(cell.fixed(j)) {
                double h=cell.h.x*cell.h.z*weight(j%3)*weight(j/9);
                Point tau=mode==Mode::Spatial ? Point{8*sx*cz,0,8*cx*sz} :
                                                  Point{-2.*cell.wall,0,-.8*cell.wall};
                for(int i:{0,2}) {
                    double actual=i==0 ? stress[k].tau.xy : stress[k].tau.yz;
                    dtau+=h*std::pow(actual-viscosity*a*tau[i],2);
                    tnorm+=h*std::pow(viscosity*a*tau[i],2);
                }
            }
        }
    }
    Errors e{sqrt(double(du/norm)),pnorm>0?sqrt(double(dp/pnorm)):0.,sqrt(double(dtau/tnorm))};
    std::cout<<"mode="<<int(mode)<<" elements="<<n<<" steps="<<steps<<" dt="<<phys.dt
             <<" velocity="<<e.u<<" pressure="<<e.p<<" wall="<<e.tau<<'\n';
    return e;
}
void tangentTest() {
    Layout l{4,3,2,1,2,1.2};
    int n=l.count()*nodes;
    std::vector<Tangent> input(n);
    std::mt19937 rng(7329);
    std::uniform_real_distribution<double> rnd(-1.,1.);
    for(auto& p:input)for(int i=0;i<3;i++)p[i]={rnd(rng),rnd(rng)};
    gpu::DeviceArray<Tangent> seed;
    seed.upload(input);
    Solver<Dual> ad(l,{{viscosity,.003},{.5,.02},{{.1,.7},0.,0.},.0005});
    ad.initialize(seed.data());
    ad.advance(4);
    auto y=read(ad.velocity(),n);
    auto perturb=[&](double h) {
        std::vector<Point> field(n);
        for(int k=0;k<n;k++) for(int j=0;j<3;j++)field[k][j]=input[k][j].v+h*input[k][j].d;
        gpu::DeviceArray<Point> init;
        init.upload(field);
        Solver<double> q(l,{viscosity+.003*h,.5+.02*h,{.1+.7*h,0,0},.0005});
        q.initialize(init.data());
        q.advance(4);
        return read(q.velocity(),n);
    };
    for(double h:{1.e-5,1.e-6}) {
        auto lo=perturb(-h),hi=perturb(h);
        double err=0,norm=0;
        for(int k=0;k<n;k++)for(int j=0;j<3;j++) {
            double d=(hi[k][j]-lo[k][j])/(2*h);
            err+=std::pow(y[k][j].d-d,2); norm+=d*d;
        }
        std::cout<<"h="<<h<<" tangent_rel="<<sqrt(err/norm)<<'\n';
        if(h<2.e-6)require(sqrt(err/norm)<1.e-6,"channel tangent");
    }
}
}
int main(int argc,char**) {
    std::cout<<std::setprecision(10)<<std::unitbuf;
    Layout l{5,4,2,2,2,1.25};
    auto steady=test<Mode::Steady>(l,20,.04);
    require(steady.u<1.e-11 && steady.tau<1.e-10,"steady pressure-driven shear");
    double last=0.;
    for(int steps:{40,80,160}) {
        auto e=test<Mode::Temporal>(l,steps,.1);
        if(last)require(last/e.u>6.5,"temporal order");
        last=e.u;
    }
    Errors prev{};
    for(int r=1;r<=(argc>1?8:4);r*=2) {
        Layout g{4*r,4*r,2*r,r,2,exp(.5/(4*r)),2*pi,2*pi};
        auto e=test<Mode::Spatial>(g,std::max(20*r,10*r*r),.06);
        if(r>1) std::cout<<"orders "<<log2(prev.u/e.u)<<' '<<log2(prev.p/e.p)<<' '<<log2(prev.tau/e.tau)<<'\n';
        if(r>=4) require(prev.u/e.u>3.6 && prev.p/e.p>2 && prev.tau/e.tau>2.8,"spatial orders");
        prev=e;
    }
    tangentTest();
}
