#include "three/membrane.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>

using namespace arborflow::three;
using arborflow::Dual;
namespace {
constexpr int count=4096;

struct Error { double integral,derivative,difference,low,high; };

// Integrate a complete, independently selected sequence of four Q2
// elements, keeping both traces at interfaces. The material plane is
// at -a, so its integral on this interval is known without any kernel.
__device__ Dual defect(double phase,bool linear) {
    Dual sum=0;
    double a=membraneOffset(1.);
    for(int j=-2;j<2;j++) for(int k=0;k<3;k++) {
        Dual d{2.*j+k+phase,1.};
        Boundary<Dual> b{};
        b.normal={1,0,0};
        b=moments(b,d,1.);
        Dual f=linear ? (d+a)*b.mu0+b.mu1 : b.mu0;
        sum=sum+f*sheet::multiplier(b,1.,k,linear)*(2*weight(k));
    }
    Dual end{4.+phase+a,1.};
    return sum-(linear ? end*end*.5 : end);
}
template<class T>
__device__ T rotated(T angle,T d,int node,bool linear) {
    auto c=scalar<T>(arborflow::cosine(angle)),s=scalar<T>(arborflow::sine(angle));
    Boundary<T> b{};
    b.normal={.8*c,.8*s,.6};
    b.distance=d;
    return sheet::multiplier(b,1.,node,linear);
}

__global__ void check(Error* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    double phase=2.*i/count;
    double a=pi*phase,d=fmod(phase*47.,2.);
    Error e{0.,0.,0.,1.,1.};
    for(int mode=0;mode<2;mode++) {
        bool linear=mode==1;
        auto err=defect(phase,linear);
        e.integral=fmax(e.integral,fabs(err.v));
        e.derivative=fmax(e.derivative,fabs(err.d));
        double h=1.e-6;
        int node=i%nodes;
        Dual t=rotated(Dual(a,1),Dual(d,.3),node,linear);
        double fd=(rotated(a+h,d+.3*h,node,linear)-rotated(a-h,d-.3*h,node,linear))/(2*h);
        if(!isfinite(err.v+err.d+t.v+t.d+fd)) e.integral=1.;
        e.difference=fmax(e.difference,fabs(t.d-fd));
        e.low=fmin(e.low,t.v);
        e.high=fmax(e.high,t.v);
    }
    out[i]=e;
}
}
int main() try {
    gpu::DeviceArray<Error> errors(count);
    check<<<blocks(count),threads>>>(errors.data());
    Error m{0,0,0,1,1};
    for(auto e:errors.download()) {
        m.integral=std::max(m.integral,e.integral);
        m.derivative=std::max(m.derivative,e.derivative);
        m.difference=std::max(m.difference,e.difference);
        m.low=std::min(m.low,e.low);
        m.high=std::max(m.high,e.high);
    }
    std::cout<<std::setprecision(12)<<"integral="<<m.integral<<" derivative="<<m.derivative
             <<" rotation_fd="<<m.difference<<" min="<<m.low<<" max="<<m.high<<std::endl;
    require(m.integral<1.e-12 && m.derivative<1.e-12 && m.low>=1. && m.high<8.,
            "axial GLL moment or positive mobility");
    require(m.difference<2.e-6,"rotating weight derivative");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
