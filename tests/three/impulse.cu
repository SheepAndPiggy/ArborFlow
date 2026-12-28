#include <arborflow/three/solver.cuh>
#include "three/basis.cuh"
#include "check.hpp"
#include <iomanip>
#include <numbers>

using namespace arborflow::three;
using arborflow::Dual;
namespace {
// Equal-area spherical coordinates about the motion axis. The quadrature
// moves with the radius. Include its area derivative in the impulse.
constexpr int samples=192;
__global__ void sphereSites(Point centre,Dual radius,double dt,PressureSite<Dual>* p) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=samples*samples) return;
    double x=2.*(k/samples+.5)/samples-1;
    double s=sqrt(1-x*x),phi=2*pi*(k%samples+.5)/samples;
    Tangent normal{x,s*cos(phi),s*sin(phi)};
    auto point=Tangent{centre.x,centre.y,centre.z}+normal*radius;
    p[k]={point,normal,-x/dt};
}
__global__ void sphereIntegral(const PressureSite<Dual>* sites,const PressureTrace<Dual>* p,
                               Dual radius,double dt,Dual* out) {
    __shared__ Dual partial[threads];
    Dual s{};
    int i=threadIdx.x;
    for(int j=i;j<samples*samples;j+=threads)
        s=s+(p[j].valid ? p[j].pressure*sites[j].normal.x : Dual(NAN));
    partial[i]=s;
    __syncthreads();
    for(int stride=threads/2;stride;stride/=2) {
        if(i<stride) partial[i]=partial[i]+partial[i+stride];
        __syncthreads();
    }
    if(!i) *out=partial[0]*radius*radius*(dt*4*pi/(samples*samples));
}
Dual impulseIntegral(DifferentiableFlow& flow,const Options& o) {
    int n=samples*samples;
    gpu::DeviceArray<PressureSite<Dual>> sites(n);
    gpu::DeviceArray<PressureTrace<Dual>> p(n);
    gpu::DeviceArray<Dual> integral(1);
    sphereSites<<<blocks(n),threads>>>(o.body.origin,o.body.radius,o.dt,sites.data());
    flow.sampleWallPressure(sites.data(),n,p.data());
    sphereIntegral<<<1,threads>>>(sites.data(),p.data(),o.body.radius,o.dt,integral.data());
    return integral.download()[0];
}

// Compare with the dilute simple-cubic potential-flow expansion at zero
// imposed pressure gradient. The convention measured here is fluid
// momentum divided by displaced mass times prescribed sphere velocity.
double check(int roots,int level,unsigned layers,double offset) {
    Options o;
    o.grid={roots,level,layers};
    constexpr double r=.125;
    o.body.radius={r,1.};
    o.body.origin={.375+offset,.5+offset*.3,.5-offset*.7};
    o.body.speed=1;
    o.body.heave=o.body.stretch=o.body.spin=0;
    DifferentiableFlow flow(o);
    Load load;
    gpu::check(cudaMemcpy(&load,flow.sampleLoad(),sizeof(load),cudaMemcpyDeviceToHost),"startup momentum");
    auto rep=flow.report();
    require(!load.valid && rep.step==0 && !rep.pressure.failures && rep.finite &&
            rep.mortars>0 && rep.fluxDivergence<1e-7,"invalid startup projection");
    double c=4*std::numbers::pi*r*r*r/3;
    double theta=(1-c)/(2+c);
    double derivative=3*c/r*(theta-3*c/((2+c)*(2+c)));
    auto pressure=impulseIntegral(flow,o);
    double fromWall=pressure.v/c;
    double pError=fabs(fromWall/theta-1),dpError=fabs(pressure.d/derivative-1);
    require(std::isfinite(pError+dpError),"incomplete spherical pressure quadrature");
    if(roots>=16 && layers>=6 && rep.minH<=1./128)
        require(pError<.01 && dpError<.05,"surface pressure impulse or derivative");
    double observed=load.fluidMomentum.x.v/c;
    double err=fabs(observed/theta-1);
    double tangent=fabs(load.fluidMomentum.x.d/derivative-1);
    double energy=fabs(2*rep.energy.v/(c*theta)-1);
    double cross=hypot(load.fluidMomentum.y.v,load.fluidMomentum.z.v)/c;
    std::cout<<"roots="<<roots<<" level="<<level<<" layers="<<layers<<" offset="<<offset
             <<" leaves="<<rep.leaves<<" h="<<rep.minH<<" theta="<<observed<<" reference="<<theta
             <<" relative="<<err<<" tangent_relative="<<tangent<<" energy_relative="<<energy
             <<" wall_theta="<<fromWall<<" wall_error="<<pError<<" wall_d_error="<<dpError
             <<" transverse="<<cross<<" weak="<<rep.weakDivergence<<'\n';
    closeTo(load.fluidVolume.v,1-c,1e-14,"exact displaced volume");
    require(err<.025 && tangent<.05 && energy<.15 && cross<.002,"sphere impulse consistency");
    return err;
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(11);
    if(argc==5) check(std::stoi(argv[1]),std::stoi(argv[2]),std::stoul(argv[3]),std::stod(argv[4]));
    else if(argc==1) {
        // Same smallest h, different outer resolution and band width.
        double narrow=check(8,5,2,.012345);
        double wide=check(16,4,6,.012345);
        require(wide<narrow && wide<.005,"insufficient outer pressure resolution");
    } else throw std::invalid_argument("expected roots level layers offset");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
