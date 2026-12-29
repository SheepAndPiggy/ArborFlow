#include "three/resolved/solver.cuh"
#include "check.hpp"
#include <complex>
#include <iomanip>
#include <vector>

using namespace arborflow::three;
using namespace arborflow::three::resolved;
namespace {
using Complex=std::complex<double>;
constexpr double omega=2*pi,nu=.01;
const Complex k=std::sqrt(Complex(0,omega/nu));

// The two wall-parallel components are the real and imaginary parts
// of a rotating pressure-driven solution. Both walls are stationary.
Complex exact(double y,double t) {
    auto shape=std::cosh(k*(1.-y))/std::cosh(k);
    return std::exp(Complex(0,omega*t))*(1.-shape);
}
__global__ void addForce(int n,double t,Point* force) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) force[i]=force[i]+Point{-omega*sin(omega*t),0.,omega*cos(omega*t)};
}
void drive(Mesh m,double t,Point* f) {
    int n=nodes*m.links.count;
    addForce<<<blocks(n),threads>>>(n,t,f);
}
struct Error {double velocity,shear,impulse;};
Error verify(int r) {
    Layout l{3,3,2*r,r,3,exp(1.6/(6*r)),3.,2.};
    int steps=400*r*r,n=nodes*l.count();
    Solver<double> flow(l,{nu,.5,{},.25/steps,drive});
    auto m=flow.mesh();
    std::vector<Layer> layers(l.layers());
    gpu::check(cudaMemcpy(layers.data(),m.layers,layers.size()*sizeof(Layer),cudaMemcpyDeviceToHost),"metrics");
    std::vector<Point> u(n);
    auto y=[&](int i){return layers[m.layerIndex(i/nodes)].point(i/nodes,i%nodes).y;};
    for(int i=0;i<n;i++) {
        auto v=exact(y(i),0.);
        u[i]={v.real(),0.,v.imag()};
    }
    gpu::DeviceArray<Point> input;
    input.upload(u);
    flow.initialize(input.data());
    gpu::DeviceArray<Point> impulse(l.wallNodes());
    std::vector<Stress<double>> stress(n);
    double e=0,scale=0,et=0,ref=0,ei=0,mag=0,normal=0;
    for(int j=1;j<=4;j++) {
        double start=flow.time();
        flow.advance(steps/4,{impulse.data(),impulse.size()});
        gpu::check(cudaMemcpy(u.data(),flow.velocity(),n*sizeof(Point),cudaMemcpyDeviceToHost),"oscillatory velocity");
        gpu::check(cudaMemcpy(stress.data(),flow.stress(),n*sizeof(Stress<double>),cudaMemcpyDeviceToHost),"wall gradients");
        auto tau=nu*k*std::tanh(k)*std::exp(Complex(0,omega*flow.time()));
        auto integrated=tau*(1.-std::exp(Complex(0,omega*(start-flow.time()))))/Complex(0,omega);
        for(auto load:impulse.download()) {
            ei+=std::norm(Complex(load.x,load.z)-integrated);
            mag+=std::norm(integrated);
        }
        for(int i=0;i<n;i++) {
            auto a=layers[m.layerIndex(i/nodes)];
            auto v=exact(y(i),flow.time());
            double w=mass(i%nodes)*a.volume;
            e+=w*std::norm(Complex(u[i].x,u[i].z)-v);
            scale+=w*std::norm(v);
            normal=std::max(normal,std::abs(u[i].y));
            if(a.fixed(i%nodes)) {
                auto measured=Complex(stress[i].tau.xy,stress[i].tau.yz)*double(-a.wall);
                et+=std::norm(measured-tau);
                ref+=std::norm(tau);
            }
        }
    }
    Error a{sqrt(e/scale),sqrt(et/ref),sqrt(ei/mag)};
    std::cout<<"layers="<<l.layers()<<" first_height="<<layers[0].h.y
             <<" dt="<<flow.physics().dt<<" steps="<<flow.step()<<" velocity="<<a.velocity
             <<" wall="<<a.shear<<" impulse="<<a.impulse<<" transverse="<<normal<<'\n';
    require(normal<1.e-10,"spurious normal velocity");
    return a;
}
}
int main() {
    std::cout<<std::setprecision(10)<<std::unitbuf;
    auto a=verify(1),b=verify(2),c=verify(4);
    std::cout<<"velocity orders "<<log2(a.velocity/b.velocity)<<" "<<log2(b.velocity/c.velocity)
             <<" wall orders "<<log2(a.shear/b.shear)<<" "<<log2(b.shear/c.shear)
             <<" impulse orders "<<log2(a.impulse/b.impulse)<<" "<<log2(b.impulse/c.impulse)<<'\n';
    require(b.velocity/c.velocity>4. && b.shear/c.shear>3. && c.shear<.005,
            "oscillatory wall resolution");
    require(b.impulse/c.impulse>8. && c.impulse<1.e-5,"oscillatory wall impulse");
}
