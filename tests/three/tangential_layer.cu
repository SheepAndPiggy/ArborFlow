#include "three/tangential_layer.cuh"
#include "check.hpp"
#include <DeviceArray.hpp>
#include <algorithm>
#include <iomanip>

using namespace arborflow::three;
using namespace arborflow::three::enrichment;
using arborflow::Dual;
namespace {
constexpr double viscosity=.00008,inner=.0375,height=.0625;
struct Input {
    Point g,near,far;
    double scale;
};
// Integrate stress and the two velocities independently with RK4,
// including a breakpoint at the end of the acceleration ramp.
double integrate(double y,double k,double g,double tau,double a,double ramp) {
    double v=0.,t=tau,lo=0.;
    auto diff=[&](double s,double t) {
        double z=s*k,d=1.-std::exp(-z/17.);
        return t/(viscosity*(1.+.41*z*d*d));
    };
    auto rate=[&](double s){return g+a*std::min(1.,s/ramp);};
    for(double hi:{std::min(ramp,y),y}) {
        double h=(hi-lo)/8192;
        for(int i=0;i<8192;i++) {
            double x=lo+i*h,m=x+h/2;
            double k1=h*rate(x),k2=h*rate(m),k4=h*rate(x+h);
            v+=h*(diff(x,t)+2*diff(m,t+k1/2)+2*diff(m,t+k2/2)+diff(x+h,t+k2))/6;
            t+=(k1+4*k2+k4)/6;
        }
        lo=hi;
    }
    return v;
}
template<class T>
__global__ void probe(Input in,T p,WallResponse<T>* out,bool bad) {
    Band<T,4> band{{.019+p*.002,.055,height},3,BandStatus::Valid};
    Vec<T> g{in.g.x+p*.01,0.,in.g.z},u{in.near.x,in.near.y,in.near.z+p*.1};
    Vec<T> v{in.far.x,in.far.y,in.far.z};
    T nu=viscosity*(1.+p*.1);
    auto r=twoHeight(band,in.scale*(1.+p*.05),nu,T(bad?height:inner),
                     rampLength(nu,dot(g,g),T(height)),g,u,v);
    if(!threadIdx.x)*out=r;
}
template<class T> WallResponse<T> run(Input p,T delta,bool bad=false) {
    gpu::DeviceArray<WallResponse<T>> out(1);
    probe<<<1,32>>>(p,delta,out.data(),bad);
    gpu::check(cudaGetLastError(),"two-height tangential response");
    return out.download()[0];
}
}
int main() {
    double worst=0.,slope=0.;
    for(double k:{0.,680.,1900.}) for(double force:{0.,.001,.03,.3}) {
        Input p{{force,0,-.4*force},{},{},k};
        Point tau{-.002,0,.001},a{-.6*force,0,.005};
        double norm=std::hypot(p.g.x,p.g.z);
        double ramp=norm>0?std::min(height,4*viscosity/std::cbrt(viscosity*norm)):height;
        for(int j:{0,2}) {
            p.near[j]=integrate(inner,k,p.g[j],tau[j],a[j],ramp);
            p.far[j]=integrate(height,k,p.g[j],tau[j],a[j],ramp);
        }
        auto exact=run(p,Dual(0,1));
        constexpr double h=1.e-6;
        auto minus=run(p,-h),plus=run(p,h);
        for(int j=0;j<3;j++) {
            auto check=[&](Dual v,double ref,double lo,double hi) {
                closeTo(v.v,ref,2.e-10,"independent viscous integration");
                double fd=(hi-lo)/(2*h);
                closeTo(v.d,fd,1.e-7,"directional derivative");
                worst=std::max(worst,std::abs(v.v-ref));
                slope=std::max(slope,std::abs(v.d-fd));
            };
            check(exact.shear[j],tau[j],minus.shear[j],plus.shear[j]);
            check(exact.acceleration[j],a[j],minus.acceleration[j],plus.acceleration[j]);
        }
        require(std::isnan(run(p,0.,true).shear.x),"coincident observations must fail");
    }
    std::cout<<std::setprecision(12)<<"response_max="<<worst<<" tangent_max="<<slope<<'\n';
}
