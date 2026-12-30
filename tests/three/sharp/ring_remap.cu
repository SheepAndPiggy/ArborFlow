#include "ring_fixture.cuh"
#include "three/sharp/advance.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <type_traits>

using namespace sharp_test;
using arborflow::Dual;
namespace {
constexpr double inner=.18523,middle=.2983,outer=.4067;
constexpr double x0=.4681,y0=.4973;

template<class T> struct Profile {
    Rings<T> r;
    bool swirl;
    __device__ Vec<T> velocity(Vec<T> p,double) const {
        auto x=p-r.centre;
        x[r.axis]=0.;
        auto q=dot(x,x);
        // Both representations contain this continuous quadratic on
        // either side of the common material radius.
        auto a=(q-inner*inner)/(middle*middle-inner*inner);
        auto b=(outer*outer-q)/(outer*outer-middle*middle);
        Vec<T> u{};
        if(!swirl)u[r.axis]=value(q)<middle*middle?a:b;
        else {
            auto h=a*b;
            auto gain=h*(1.+.4*radial::cosine(p[r.axis]*(2.*pi)));
            u[r.u()]=-x[r.v()]*gain;
            u[r.v()]= x[r.u()]*gain;
            u[r.axis]=h*(.3+.2*x[r.u()]);
        }
        return u;
    }
};

template<class T>
__global__ void randomModes(Space<T> s,Vec<T>* u) {
    int c=blockIdx.x,k=threadIdx.x;
    if(k>=nodes)return;
    int i=c*nodes+k;
    T a=k<s.mass[c].first()?T(0.):root(s.domain.groups[c].volume)*.1;
    u[i]=Vec<T>{sin(.21*i),cos(.37*i),sin(.069*i)}*a;
}

template<class T>
T variable(double x,double rate,double h) {
    if constexpr(std::is_same_v<T,Dual>)return {x+rate*h,rate};
    else return x+rate*h;
}
template<class T> struct TransferSample {
    std::vector<Vec<T>> raw,projected;
    std::vector<int> groups;
    int pairs;
};
template<class T>
auto means(Space<T> s,const Vec<T>* u) {
    gpu::DeviceArray<Field<T>> f(s.domain.count);
    reconstruct(s,u,f.data());
    auto field=f.download();
    auto groups=copy(s.domain.groups,s.domain.count);
    std::vector<Tangent> result(s.domain.count);
    for(int c=0;c<s.domain.count;c++)for(int j=0;j<3;j++) {
        Dual a=field[c].mean[j],b=groups[c].volume;
        result[c][j]={a.v*b.v,a.v*b.d+a.d*b.v};
    }
    return result;
}

template<class T>
TransferSample<T> run(int axis,bool frame,bool next,double h,bool bench=false,
                      TransferFit fit=TransferFit::Mass) {
    Vec<T> delta{};
    delta[(axis+1)%3]=variable<T>(.0513,.014,h);
    delta[(axis+2)%3]=variable<T>(-.0251,-.011,h);
    delta[axis]=variable<T>(1.137,.013,h);
    RingSpace<T> first(8,axis,x0,y0,{inner,.2289,middle,.374,outer},true,2,.35,frame,true);
    RingSpace<T> second(9,axis,variable<T>(x0+.0513,.014,h),variable<T>(y0-.0251,-.011,h),
                        {inner,.201,.251,middle,.328,.381,outer},true,3,.35,next,true);
    auto src=first.channel.region(),dst=second.channel.region();
    auto a=first.s,b=second.s;
    int n=a.domain.count,m=b.domain.count;
    gpu::DeviceArray<Vec<T>> u(n*nodes),v(m*nodes),w(m*nodes);
    Overlaps<T> plan;
    Remap<T> remap;
    randomModes<<<n,32>>>(a,u.data());
    if(h==0.) {
        auto self=plan.build(src,src,{});
        gpu::DeviceArray<Vec<T>> out(n*nodes);
        remap.apply(self,a,u.data(),a,out.data());
        auto x=u.download(),y=out.download();
        double norm=0.,error=0.;
        for(std::size_t i=0;i<x.size();i++)for(int j=0;j<3;j++) {
            norm+=std::pow(Dual(x[i][j]).v,2);
            error+=std::pow(Dual(x[i][j]).v-Dual(y[i][j]).v,2);
        }
        std::cout<<"axis="<<axis<<" frame="<<frame<<" identity="<<sqrt(error/norm)<<'\n';
        require(error<1.e-18*norm,"annular identity projection");
    }
    auto map=plan.build(src,dst,delta);
    require(!map.contact,"nonsmooth overlap");
    remap.apply(map,a,u.data(),b,v.data());
    TransferSample<T> result{v.download(),{},copy(b.domain.group,b.domain.mesh.count),map.count};
    auto before=means(a,u.data()),after=means(b,v.data());
    auto constraints=copy(remap.means(),m);
    double raw=0.,corrected=0.,total=0.,derivative=0.,e0=0.,e1=0.;
    for(auto t:u.download())for(int j=0;j<3;j++)e0+=std::pow(Dual(t[j]).v,2);
    for(auto t:result.raw)for(int j=0;j<3;j++)e1+=std::pow(Dual(t[j]).v,2);
    for(int j=0;j<3;j++) {
        long double x=0.,dx=0.;
        for(auto& p:before){x+=p[j].v;dx+=p[j].d;}
        for(int c=0;c<m;c++) {
            Dual z=after[c][j],target=constraints[c].integral[j];
            raw=std::max(raw,std::abs(Dual(constraints[c].defect[j]).v));
            corrected=std::max(corrected,std::abs(z.v-target.v));
            derivative=std::max(derivative,std::abs(z.d-target.d));
            x-=z.v;dx-=z.d;
        }
        total=std::max(total,std::abs(double(x)));
        derivative=std::max(derivative,std::abs(double(dx)));
    }
    std::cout<<"groups="<<n<<"->"<<m<<" pairs="<<map.count<<" rotating="<<frame<<"->"<<next
             <<" gap="<<raw<<" corrected="<<corrected<<" global="<<total<<" derivative="<<derivative
             <<" energy="<<e1/e0<<'\n';
    require(raw>1.e-10 && corrected<1.e-12 && total<1.e-10 && derivative<1.e-9,"mixed moment balance");
    require(e1>0. && e1<e0,"rough field energy");
    if(bench) {
        using Clock=std::chrono::steady_clock;
        for(int i=0;i<5;i++) {
            auto t=Clock::now();
            map=plan.build(src,dst,delta);
            gpu::check(cudaDeviceSynchronize(),"finish intersections");
            auto mid=Clock::now();
            remap.apply(map,a,u.data(),b,v.data());
            gpu::check(cudaDeviceSynchronize(),"finish mixed projection");
            auto end=Clock::now();
            std::cout<<"overlap_ms="<<std::chrono::duration<double,std::milli>(mid-t).count()
                     <<" remap_ms="<<std::chrono::duration<double,std::milli>(end-mid).count()<<'\n';
        }
    }
    arborflow::three::sharp::Gradient<T> left,right;
    auto op=left.build(a,true),target=right.build(b,true);
    Momentum<T> source(op),dest(target);
    source.initialize(u.data(),Profile<T>{src.rings,false},0.);
    dest.initialize(w.data(),Profile<T>{dst.rings,false},0.);
    remap.apply(map,a,u.data(),b,v.data());
    auto obtained=v.download(),expected=w.download();
    double exact=0.,tangent=0.;
    for(std::size_t i=0;i<obtained.size();i++)for(int j=0;j<3;j++) {
        Dual x=obtained[i][j],y=expected[i][j];
        exact+=std::pow(x.v-y.v,2);
        tangent+=std::pow(x.d-y.d,2);
    }
    std::cout<<"profile="<<sqrt(exact)<<" tangent="<<sqrt(tangent)<<'\n';
    require(exact<1.e-19 && tangent<1.e-16,"loss of common quadratic");

    // A non-polynomial field with a nonzero axial mean. The total
    // periodic momentum is imposed after the joint pressure projection.
    Advance<T> old(op,{.001,0.}),now(target,{.001,0.});
    old.initialize(Profile<T>{src.rings,true},0.,fit);
    if(h==0. && frame && next) {
        Overlaps<T> same;
        auto identity=same.build(src,src,{});
        Advance<T> repeated(op,{.001,0.});
        repeated.transfer(old,identity,remap,Profile<T>{src.rings,true},0.,fit);
        auto x=copy(old.velocity(),n*nodes),y=copy(repeated.velocity(),n*nodes);
        double error=0.,norm=0.;
        for(int i=0;i<n*nodes;i++)for(int j=0;j<3;j++) {
            error+=std::pow(Dual(x[i][j]).v-Dual(y[i][j]).v,2);
            norm+=std::pow(Dual(x[i][j]).v,2);
        }
        std::cout<<"joint_identity="<<sqrt(error/norm)<<'\n';
        require(error<1.e-18*norm,"unchanged space filtered an admissible state");
    }
    now.transfer(old,map,remap,Profile<T>{dst.rings,true},0.,fit);
    auto report=copy(remap.report(),1).front();
    auto final=means(b,now.velocity()),start=means(a,old.velocity());
    double gap=0.,dgap=0.,initial=0.;
    for(auto v:copy(old.velocity(),n*nodes))for(int j=0;j<3;j++)
        initial+=.5*std::pow(Dual(v[j]).v,2);
    for(int j=0;j<3;j++) {
        long double v=0.,d=0.;
        for(auto& p:start){v+=p[j].v;d+=p[j].d;}
        for(auto& p:final){v-=p[j].v;d-=p[j].d;}
        gap=std::max(gap,std::abs(double(v)));
        dgap=std::max(dgap,std::abs(double(d)));
    }
    gpu::DeviceArray<T> residual(m*np);
    divergence(target,now.velocity(),residual.data());
    double div=0.,ddiv=0.;
    for(Dual x:residual.download()){div+=x.v*x.v;ddiv+=x.d*x.d;}
    double mapped=Dual(report.mappedEnergy).v,finalEnergy=Dual(report.finalEnergy).v;
    std::cout<<"periodic_deficit="<<Dual(report.projectedGap[axis]).v<<" final="<<gap
             <<" tangent="<<dgap<<" div="<<sqrt(div)<<" ddiv="<<sqrt(ddiv)
             <<" mixed_ratio="<<mapped/initial<<" joint_ratio="<<finalEnergy/mapped
             <<" total_ratio="<<finalEnergy/initial<<'\n';
    require(gap<1.e-10 && dgap<1.e-9 && div<1.e-18 && ddiv<1.e-16,"joint ring constraint");
    require(std::abs(finalEnergy/initial-1.)<.001,"resolved swirl energy change");
    result.projected=copy(now.velocity(),m*nodes);
    return result;
}

double difference(const std::vector<Tangent>& ad,const std::vector<Point>& a,
                  const std::vector<Point>& b,double h) {
    require(a.size()==ad.size() && ad.size()==b.size(),"changed projection dimensions");
    double error=0.,ref=0.;
    for(std::size_t i=0;i<a.size();i++)for(int j=0;j<3;j++) {
        double fd=(b[i][j]-a[i][j])/(2.*h);
        error+=std::pow(ad[i][j].d-fd,2);
        ref+=fd*fd;
    }
    return sqrt(error/ref);
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    run<double>(0,false,false,0.);
    run<double>(1,true,false,0.);
    run<double>(2,false,true,0.);
    run<double>(2,true,true,0.,argc>1);
    for(auto fit:{TransferFit::Mass,TransferFit::WallGradient}) {
        std::cout<<"gradient_fit="<<(fit==TransferFit::WallGradient)<<'\n';
        auto ad=run<Dual>(2,true,true,0.,false,fit);
        for(double h:{1.e-5,2.e-6}) {
            auto x=run<double>(2,true,true,-h,false,fit),y=run<double>(2,true,true,h,false,fit);
            require(ad.groups==x.groups && x.groups==y.groups && ad.pairs==x.pairs && x.pairs==y.pairs,
                    "changed remap signature");
            double a=difference(ad.raw,x.raw,y.raw,h);
            double b=difference(ad.projected,x.projected,y.projected,h);
            std::cout<<"h="<<h<<" raw_fd="<<a<<" joint_fd="<<b<<'\n';
            require(a<1.e-4 && b<1.e-4,"annular remap sensitivity");
        }
    }
}
