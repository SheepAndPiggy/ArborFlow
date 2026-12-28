#include "three/enrichment.cuh"
#include "check.hpp"
#include <DeviceArray.hpp>
#include <algorithm>
#include <array>
#include <iomanip>
#include <vector>

using namespace arborflow::three;
using arborflow::Dual;
using enrichment::Response;
using enrichment::Space;
namespace {
template<class T> struct Input { T start,h,scale,physical; };
template<Space space,class T>
__global__ void evaluate(const Input<T>* in,Response<T>* out,int n) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=n) return;
    auto p=in[i];
    auto [x,w]=normal_rule::quadrature();
    T nu=enrichment::ratio((p.start+p.h*x)*p.physical);
    auto a=enrichment::element<space>(p.start,p.h,p.scale,nu);
    if(threadIdx.x%32==0) out[i]=a;
}

template<Space space,class T>
auto run(const std::vector<Input<T>>& p,bool bench=false) {
    int n=int(p.size());
    gpu::DeviceArray<Input<T>> in(n);
    gpu::DeviceArray<Response<T>> out(n);
    in.upload(p);
    auto launch=[&] { evaluate<space><<<(n+3)/4,128>>>(in.data(),out.data(),n); };
    launch();
    if(bench) {
        cudaEvent_t a,b;
        gpu::check(cudaEventCreate(&a),"start");
        gpu::check(cudaEventCreate(&b),"stop");
        std::array<float,7> time;
        for(auto& t:time) {
            gpu::check(cudaEventRecord(a),"record start");
            for(int i=0;i<20;i++) launch();
            gpu::check(cudaEventRecord(b),"record end");
            gpu::check(cudaEventSynchronize(b),"sync");
            gpu::check(cudaEventElapsedTime(&t,a,b),"elapsed");
        }
        std::sort(time.begin(),time.end());
        std::cout<<"space="<<(space==Space::Q2 ? "Q2" : space==Space::Q4 ? "Q4" : "enriched")<<" elements="<<n<<" median_ms="<<time[3]/20<<'\n';
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    gpu::check(cudaGetLastError(),"normal response");
    return out.download();
}
// Independent midpoint integration of nu(y) u'(y) = tau + force*y.
double integral(Input<double> p,double tau,double force) {
    double v=0;
    constexpr int n=131072;
    for(int i=0;i<n;i++) {
        double y=p.start+p.h*((i+.5)/n);
        double z=y*p.physical,d=1.-std::exp(-z/17.);
        v+=(tau+force*y)/(1.+.41*z*d*d);
    }
    return v*p.h/n;
}
}
int main(int argc,char**) {
    std::cout<<std::setprecision(10);
    std::vector<Input<double>> p;
    for(double s:{0.,1.,10.,30.,80.,160.,320.}) p.push_back({0.,1.,s,s});
    auto a=run<Space::Enriched>(p),b=run<Space::Q2>(p);
    require(a.front().rank==2 && a.back().rank==4,"rank handling");
    for(unsigned i=0;i<p.size();i++) {
        double err=0,base=0;
        for(double tau:{-1.,0.,1.}) {
            constexpr double force=.8;
            double v=integral(p[i],tau,force);
            auto error=[&](auto r){return std::abs((v-r.first*force)/r.mean-tau);};
            err=std::max(err,error(a[i]));
            base=std::max(base,error(b[i]));
        }
        std::cout<<"height_plus="<<p[i].scale<<" rank="<<a[i].rank<<" error="<<err<<" q2="<<base<<'\n';
        require(err<2.e-5 && (i==0 || err<base),"manufactured wall flux");
        closeTo(a[i].left,1.,1.e-9,"wall gradient");
        closeTo(a[i].gradient,0.,1.e-9,"zero shear under pure forcing");
    }
    // No exact representation: use a different damping scale for the
    // basis and the physical equation. Compare both against the integral.
    std::vector<Input<double>> mismatch;
    for(double z:{10.,30.,80.,160.,320.})
        for(double f:{.5,.8,1.2,2.}) mismatch.push_back({0.,1.,z*f,z});
    auto enriched=run<Space::Enriched>(mismatch),polynomial=run<Space::Q2>(mismatch);
    auto quartic=run<Space::Q4>(mismatch);
    double e2=0,q2=0,q4=0,worstFlux=0;
    int count=0;
    for(unsigned i=0;i<mismatch.size();i++) {
        for(double tau:{-1.,0.,1.}) {
            double v=integral(mismatch[i],tau,.8);
            auto error=[&](auto r){return std::abs((v-r.first*.8)/r.mean-tau);};
            double e=error(enriched[i]),q=error(polynomial[i]);
            require(std::isfinite(e+q),"non-finite flux");
            q4+=std::pow(error(quartic[i]),2);
            e2+=e*e; q2+=q*q; worstFlux=std::max(worstFlux,e);
            ++count;
        }
    }
    std::cout<<"mismatched="<<count<<" rms="<<sqrt(e2/count)<<" max="<<worstFlux
             <<" q2_rms="<<sqrt(q2/count)<<" q4_rms="<<sqrt(q4/count)<<'\n';
    require(e2<q2 && e2<q4 && worstFlux<.05,"mismatched enrichment");
    // Perturb the physical diffusion independently of the trial space.
    std::vector<Input<Dual>> dirs={{{.02,.01},{.6,-.05},{35.,4.},{62.,-2.}},
                                  {{.3,.02},{.2,.04},{100.,-7.},{40.,.1}}};
    auto perturbed=[&](double e) {
        std::vector<Input<double>> cases;
        auto at=[&](Dual x){return x.v+e*x.d;};
        for(auto d:dirs) cases.push_back({at(d.start),at(d.h),at(d.scale),at(d.physical)});
        return run<Space::Enriched>(cases);
    };
    auto ad=run<Space::Enriched>(dirs);
    double worst=0;
    for(double e:{1.e-4,1.e-5}) {
        auto m=perturbed(-e),r=perturbed(e);
        for(unsigned i=0;i<dirs.size();i++) {
            require(ad[i].rank==4 && m[i].rank==4 && r[i].rank==4,"rank changed");
            auto check=[&](Dual v,double l,double u) {
                double err=std::abs(v.d-(u-l)/(2*e));
                require(err<1.e-7,"normal response derivative");
                worst=std::max(worst,err);
            };
            check(ad[i].mean,m[i].mean,r[i].mean);
            check(ad[i].first,m[i].first,r[i].first);
            check(ad[i].left,m[i].left,r[i].left);
            check(ad[i].gradient,m[i].gradient,r[i].gradient);
        }
    }
    std::cout<<"tangent_max="<<worst<<'\n';
    if(argc>1) {
        std::vector<Input<double>> batch;
        for(int i=0;i<65536;i++) batch.push_back(p[i%p.size()]);
        run<Space::Q2>(batch,true);
        run<Space::Q4>(batch,true);
        run<Space::Enriched>(batch,true);
    }
}
