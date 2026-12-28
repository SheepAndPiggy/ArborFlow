#include "three/wall_layer.cuh"
#include "check.hpp"
#include <DeviceArray.hpp>
#include <algorithm>
#include <array>
#include <vector>

using namespace arborflow::three::wall_layer;
using arborflow::Dual;

namespace {
template<class T> __global__ void invert(const Input<T>* in,Result<T>* out,int count) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=count)return;
    auto ans=estimate(in[i]);
    if(threadIdx.x%32==0)out[i]=ans;
}
template<class T> auto run(const std::vector<Input<T>>& a) {
    gpu::DeviceArray<Input<T>> in(a.size());
    gpu::DeviceArray<Result<T>> out(a.size());
    in.upload(a);
    invert<<<(a.size()+3)/4,128>>>(in.data(),out.data(),int(a.size()));
    gpu::check(cudaGetLastError(),"two-height wall fit");
    return out.download();
}

// Independent forward integration in dimensional y. Advance stress
// times metric^2 and velocity divided by the metric by RK4. Do not
// use the antiderivatives, quadrature or root search from the fit.
struct Case {
    double nu,h,k,g,tau,c;
    double velocity(double end) const {
        double e=1.e-6*(nu/h)*(nu/h);
        double p=std::cbrt((nu*g)*(nu*g)+e*e*e);
        double speed=std::sqrt(std::hypot(tau,e)+p);
        double limit=std::min(h,4.*nu/std::sqrt(p));
        auto stress=[&](double y) {
            double a=1.-k*y;
            return a*a*(g+c*std::min(1.,y/limit));
        };
        auto rate=[&](double y,double r) {
            double a=1.-k*y;
            double f=1.-std::exp(-y*speed/(17.*nu));
            return r/(a*a*a*(nu+.41*y*speed*f*f));
        };
        double r=tau,v=0.,lo=0.;
        for(double hi:{std::min(limit,end),end}) {
            constexpr int steps=4096;
            double dy=(hi-lo)/steps;
            for(int i=0;i<steps;i++) {
                double a=lo+i*dy,b=a+.5*dy;
                double k1=dy*stress(a),k2=dy*stress(b),k4=dy*stress(a+dy);
                v+=dy*(rate(a,r)+2.*rate(b,r+.5*k1)+2.*rate(b,r+.5*k2)+rate(a+dy,r+k2))/6.;
                r+=(k1+4.*k2+k4)/6.;
            }
            lo=hi;
        }
        return v*(1.-k*end);
    }
};
}
int main() try {
    const Case cases[]={
        {.001,.1,0.,0.,0.,0.},
        {.001,.075,0.,0.,.003,0.},
        {.001,.075,0.,0.,-.003,0.},
        {.001,.075,0.,0.,.003,.001},
        {1./2800,.125,-1.8,.114,-.001,-.118},
        {1./2800,.125,-1.8,-.114,.001,.118},
        {1./10595,.115,.7,.12,-.0011,-.122},
        {1./10595,.1,.52,-.15,.001,.156},
        {1./10595,.1,.52,-.15,0.,.156},
        {1./2800,.125,-1.8,.114,0.,-.118},
        {.01,.035,-.6,.114,.064,-.2},
        {.00001,.11,.3,.002,.001,-.0013}
    };
    std::vector<Input<double>> p;
    std::vector<Input<Dual>> ad;
    for(auto a:cases) {
        double u=a.velocity(.6*a.h),v=a.velocity(a.h);
        p.push_back({a.nu,a.h,a.k,a.g,u,v});
        ad.push_back({{a.nu,a.nu*.03},{a.h,-a.h*.1},{a.k,.15},{a.g,-a.g*.07},
                      {u,.2*u},{v,-.1*v}});
    }
    auto result=run(p);
    auto tangent=run(ad);
    for(unsigned i=0;i<p.size();i++) {
        auto r=result[i];
        auto a=cases[i];
        require(r.roots==1 && r.residual<2.e-14,"wall fit did not converge");
        closeTo(r.shear,a.tau,1.e-11,"signed stress");
        closeTo(r.acceleration,a.c,2.e-10,"signed source");
        closeTo(r.middle,a.velocity(.8*a.h),1.e-10,"unused middle velocity");
        require(tangent[i].roots==1,"missing tangent");
        closeTo(tangent[i].shear.v,r.shear,1.e-12,"tangent changed primal");
    }
    // Difference the inverse problem, independently perturbing the
    // fluid samples and the shape, gradient, viscosity and height.
    for(double step:{1.e-5,3.e-6}) {
        auto perturbed=[&](double eps) {
            auto q=p;
            auto move=[&](Dual v){return v.v+eps*v.d;};
            for(unsigned i=0;i<q.size();i++) {
                auto a=ad[i];
                q[i]={move(a.nu),move(a.h),move(a.k),move(a.G),move(a.U1),move(a.U2)};
            }
            return run(q);
        };
        auto hi=perturbed(step),lo=perturbed(-step);
        for(unsigned i=0;i<p.size();i++) {
            if(cases[i].tau==0.)continue; // a finite step can straddle the small regularization interval
            require(hi[i].roots==1 && lo[i].roots==1,"perturbed fit invalid");
            auto t=tangent[i];
            closeTo(t.shear.d,(hi[i].shear-lo[i].shear)/(2*step),2.e-9,"stress tangent");
            closeTo(t.middle.d,(hi[i].middle-lo[i].middle)/(2*step),1.e-8,"middle tangent");
            closeTo(t.acceleration.d,(hi[i].acceleration-lo[i].acceleration)/(2*step),1.e-8,"source tangent");
        }
    }
    // A crest station from the n=96 Re_H=10595 run has three
    // possible stresses. Retain it to detect arbitrary root selection.
    auto bad=run<double>({
        {1./10595,.234375,-1.042395083236,-.0033536988887702,.23380274329440148,.5671466791882768},
        {0.,.075,0.,0.,1.,1.},{.01,.5,2.,0.,1.,1.},{.01,.1,0.,0.,NAN,1.},
        {.001,.075,0.,0.,1.e8,1.e8}});
    require(bad[0].roots==3 && bad[0].shear==0.,"ambiguous branch accepted");
    for(int i=1;i<=3;i++) require(bad[i].roots==-1,"invalid input accepted");
    require(bad[4].roots==0,"root outside scanned range");
    std::cout<<"12 profiles, two tangent steps and ambiguous wall fits checked\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
