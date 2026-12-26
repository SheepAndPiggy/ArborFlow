#include "channel_stress.cuh"
#include "three/forest.cuh"
#include "check.hpp"
#include <iomanip>

using namespace diffibm::three;
namespace {
using diffibm::Dual;
constexpr double nu=.00006864812618,match=.0625;

// Independent scalar bisection in extended precision.
long double shear(long double speed,long double viscosity) {
    if(!speed) return 0;
    long double target=speed*match/viscosity;
    long double lo=0,hi=sqrtl(target);
    for(int j=0;j<88;j++) {
        long double x=(lo+hi)/2,a=.41L*x;
        long double y=x+(expm1l(a)-a-a*a/2-a*a*a/6)/9.8L;
        if(x*y<target) lo=x;
        else hi=x;
    }
    return speed*speed/(hi*hi);
}

__global__ void probeStress(Tangent* out) {
    int i=threadIdx.x;
    double speed=i==0 ? 0 : exp2(double(i-22));
    Tangent v{Dual(.6*speed,.6),3,Dual(-.8*speed,-.8)};
    out[i]=channel_model::stress(v,match,Dual(nu));
}
__global__ void checkInverse(Dual* values) {
    int i=threadIdx.x;
    double u=.125+i;
    double a=.41*u;
    double y=u+(expm1(a)-a-.5*a*a-a*a*a/6)/9.8;
    double slope=1+.41*(expm1(a)-a-.5*a*a)/9.8;
    values[i]=channel_model::velocityPlus(Dual(y,slope));
}
void constitutive() {
    gpu::DeviceArray<Dual> inverse(24);
    checkInverse<<<1,24>>>(inverse.data());
    auto s=inverse.download();
    for(int i=0;i<24;i++) {
        closeTo(s[i].v,.125+i,1e-11,"Spalding profile inversion");
        closeTo(s[i].d,1.,1e-11,"Spalding profile tangent");
    }
    gpu::DeviceArray<Tangent> response(28);
    probeStress<<<1,28>>>(response.data());
    auto values=response.download();
    double worst=0;
    for(int i=0;i<28;i++) {
        long double speed=i==0 ? 0 : exp2l(i-22);
        long double h=1e-5L*speed;
        double expected=shear(speed,nu);
        double derivative=i==0 ? nu/match : (shear(speed+h,nu)-shear(speed-h,nu))/(2*h);
        auto a=values[i];
        closeTo(a.x.v,.6*expected,1e-13*(expected+1),"equilibrium stress");
        closeTo(a.z.v,-.8*expected,1e-13*(expected+1),"spanwise stress");
        closeTo(a.y.v,0,0,"wall-normal traction");
        worst=std::max(worst,fabs(a.x.d/(.6*derivative)-1));
        require(fabs(a.z.d/(-.8*derivative)-1)<2e-8,"spanwise stress derivative");
    }
    std::cout<<"stress derivative relative="<<worst<<'\n';
    require(worst<2e-8,"stress derivative");
}

template<class T> __global__ void plane(Grid g,double eps,Boundary<T>* wall) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    auto y=g.cells[k/nodes].node(k%nodes).y-.5;
    Boundary<T> b{};
    b.normal.y=y<0 ? 1. : -1.;
    wall[k]=moments(b,T(.25-fabs(y)),eps);
}
template<class T>
void measure(Grid g,const Frame*,double eps,const int*,double,Boundary<T>* wall) {
    plane<<<blocks(g.count*nodes),threads>>>(g,eps,wall);
}
template<class T>
Load run(const mesh3d::DeviceMesh3D& mesh,Dual viscosity,int steps,bool profile) {
    Options o;
    o.grid={8,3,2};
    o.dt=.0005;
    o.viscosity=viscosity;
    o.stationaryBoundary=true;
    o.background={.45,0,-.6};
    o.drive.x=.01;
    channel_model::PlaneStress<T> model;
    Solver<T> flow(o,mesh,nullptr,measure<T>,std::ref(model),
                   profile ? model.reconstruction() : WallProfile<T>{});
    if(!profile) model.setup(flow.grid(),32);
    flow.sampleLoad();
    flow.advance(steps);
    Load f;
    gpu::check(cudaMemcpy(&f,flow.sampleLoad(),sizeof(f),cudaMemcpyDeviceToHost),"wall force");
    auto a=flow.report();
    require(f.valid && a.finite && a.pressure.failures==0 && a.fluxDivergence<1e-8,"channel trajectory");
    return f;
}
void integrated(bool profile) {
    mesh::Geometry m;
    for(double y:{.25,.75}) {
        unsigned k=m.positions.size();
        for(int i=0;i<4;i++) m.positions.push_back({double(i%2),y,double(i/2)});
        m.triangles.push_back({k,k+1,k+2});
        m.triangles.push_back({k+1,k+3,k+2});
    }
    surface::SurfaceData shape;
    shape.build(m,{},false);
    Forest forest({8,3,2});
    forest.update(shape.view());
    auto mesh=forest.mesh();
    auto initial=run<double>(mesh,nu,1,profile);
    double expected=2*shear(.75,nu);
    std::cout<<"one step Fx="<<initial.force.x.v<<" Fz="<<initial.force.z.v
             <<" expected="<<expected<<" relative="<<fabs(initial.force.x.v/(.6*expected)-1)<<'\n';
    closeTo(initial.force.x.v,.6*expected,expected*1e-4,"streamwise momentum balance");
    closeTo(initial.force.z.v,-.8*expected,expected*1e-4,"spanwise momentum balance");
    closeTo(initial.force.y.v,0.,1e-10,"normal force");
    auto ad=run<Dual>(mesh,{nu,1.},6,profile);
    double h=1e-8;
    auto plus=run<double>(mesh,nu+h,6,profile),minus=run<double>(mesh,nu-h,6,profile);
    double fd=(plus.force.x.v-minus.force.x.v)/(2*h);
    std::cout<<"viscosity tangent="<<ad.force.x.d<<" fd="<<fd
             <<" relative="<<fabs(ad.force.x.d/fd-1)<<'\n';
    require(fabs(ad.force.x.d/fd-1)<1e-4,"traction path tangent");
}
}
int main() {
    std::cout<<std::unitbuf<<std::setprecision(12);
    constitutive();
    integrated(false);
    integrated(true);
}
