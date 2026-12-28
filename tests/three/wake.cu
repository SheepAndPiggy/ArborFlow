#include "three/basis.cuh"
#include <arborflow/three/solver.cuh>
#include "check.hpp"
#include <chrono>
#include <iomanip>

using namespace arborflow::three;
namespace {
constexpr double radius=.21,translation=.6,rate=4;
// An inviscid exact solution: in the translating frame the radial
// acceleration is balanced by p=-rate^2 R^2 (1-r^2/R^2)^9 / 18.
__host__ __device__ Point vortex(Point x,double t) {
    double a=x.x-.87-translation*t,b=x.y-.46;
    a-=nearbyint(a);
    b-=nearbyint(b);
    double f=fmax(0.,1-(a*a+b*b)/(radius*radius));
    double omega=rate*f*f*f*f;
    return {translation-omega*b,omega*a,0};
}
__global__ void seed(Grid g,Point* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<g.count*nodes) u[k]=vortex(g.cells[k/nodes].node(k%nodes),0);
}
void initial(Grid g,const Options&,Point* u) {
    seed<<<blocks(g.count*nodes),threads>>>(g,u);
}
__global__ void compare(Grid g,const Point* u,double time,double2* error) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    auto cell=g.cells[c];
    double2 sum{};
    for(int j=0;j<nodes;j++) {
        auto x=vortex(cell.node(j),time);
        auto e=u[c*nodes+j]-x;
        x.x-=translation;
        double w=mass(j)*cell.h*cell.h*cell.h;
        sum.x+=w*dot(e,e);
        sum.y+=w*dot(x,x);
    }
    error[c]=sum;
}
struct Result { int start,final; double error; };
Result study(int roots,int level,int steps,int interval,double tol) {
    Options o;
    o.immersed=false;
    o.grid={roots,level,1};
    o.dt=.5/steps;
    o.wakeTolerance=tol;
    o.adaptEvery=interval;
    o.viscosity=o.wale=0; // manufactured Euler limit only
    Flow flow(o,initial);
    auto first=flow.report();
    auto start=std::chrono::steady_clock::now();
    flow.advance(steps);
    gpu::check(cudaDeviceSynchronize(),"advect vortex");
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/steps;
    auto r=flow.report();
    auto g=flow.grid();
    gpu::DeviceArray<double2> error(g.count);
    compare<<<blocks(g.count),threads>>>(g,flow.velocity(),r.time,error.data());
    double diff=0,ref=0;
    for(auto a:error.download()) { diff+=a.x; ref+=a.y; }
    double err=sqrt(diff/ref);
    std::cout<<"roots="<<roots<<" level="<<level<<" tol="<<tol<<" interval="<<interval
             <<" steps="<<steps<<" leaves="<<first.leaves<<".."<<r.leaves<<" mortars="<<r.mortars
             <<" changes="<<r.changes<<" relative="<<err<<" flux_div="<<r.fluxDivergence
             <<" momentum="<<r.momentum.x.v-first.momentum.x.v<<" ms="<<ms<<'\n';
    require(r.mortars>0 && r.finite && !r.pressure.failures && r.fluxDivergence<1e-7,
            "invalid vorticity-adapted state");
    require(interval ? r.changes>1 : r.changes==0,"unexpected regrid count");
    closeTo(r.momentum.x.v,first.momentum.x.v,1e-10,"net streamwise momentum");
    closeTo(r.momentum.y.v,first.momentum.y.v,1e-10,"net transverse momentum");
    return {first.leaves,r.leaves,err};
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(10);
    if(argc==6) {
        study(std::stoi(argv[1]),std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]),std::stod(argv[5]));
    } else {
        auto frozen=study(8,3,250,0,.06);
        auto moving=study(8,3,250,10,.06);
        require(frozen.start==moving.start && moving.error<frozen.error,"tracking a periodic vortex");
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
