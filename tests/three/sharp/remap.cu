#include "regions.cuh"
#include "three/sharp/remap.cuh"
#include "three/sharp/advance.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <type_traits>

using namespace sharp_test;
using arborflow::Dual;
namespace {
template<class T> struct Profile {
    T a,b;
    double amplitude=1.;
    __device__ Vec<T> velocity(Vec<T> x,double) const {
        T v=(x.z-a)*(b-x.z)*amplitude;
        return {v,-.3*v,0.};
    }
};

struct Eddy {
    double z;
    template<class T> __device__ Vec<T> velocity(Vec<T> p,double) const {
        T h=(p.z-z)*(.52+z-p.z);
        if constexpr(std::is_same_v<T,double>)
            return {h*(1.+.42*sin(2.*pi*p.y)),h*(.2+.4*cos(2.*pi*p.x)),0.};
        else return {h*(1.+.42*sine(2.*pi*p.y)),h*(.2+.4*cosine(2.*pi*p.x)),0.};
    }
};

template<class T>
__global__ void randomField(Space<T> s,Vec<T>* u) {
    int c=blockIdx.x,j=threadIdx.x;
    if(j>=nodes)return;
    int i=c*nodes+j;
    T a=j<s.mass[c].first() ? T(0.):root(s.domain.groups[c].volume)*.12;
    u[i]=Vec<T>{sin(.21*i),cos(.37*i),sin(.069*i)}*a;
}

template<class T> struct Report {
    std::vector<Vec<T>> y;
    std::vector<int> pattern;
    double energy=0.,defect=0.,corrected=0.,global=0.,derivative=0.;
};

template<class T>
Report<T> test(int roots,int newRoots,Tangent d,T shift,bool random,bool identity=false,bool bench=false) {
    Vec<T> n{};
    for(int i=0;i<3;i++) {
        if constexpr(std::is_same_v<T,double>)n[i]=d[i].v;
        else n[i]=d[i];
    }
    Dual z=n.z,ds=shift;
    auto translate=[&](double c)->T {
        if constexpr(std::is_same_v<T,double>)return c+z.v*ds.v;
        else return {c+z.v*ds.v,z.v*ds.d+z.d*ds.v};
    };
    std::vector<T> old{.413,.495,.654,.735};
    std::vector<T> dest{translate(.413),translate(.459),translate(.53),translate(.622),
                        translate(.698),translate(.735)};
    LayerSpace<T> first(roots,1,n,old);
    LayerSpace<T> second(newRoots,identity?1:2,n,identity?old:dest);
    auto source=first.op.space,target=second.op.space;
    int a=source.domain.count,b=target.domain.count;
    gpu::DeviceArray<Vec<T>> u(a*nodes),y(b*nodes),reference(b*nodes);
    gpu::DeviceArray<Field<T>> original(a),projected(b);
    Momentum<T> initial(first.op),expected(second.op);
    if(random)randomField<<<a,32>>>(source,u.data());
    else initial.initialize(u.data(),Profile<T>{old.front(),old.back()},0.);
    if(!random)expected.initialize(reference.data(),Profile<T>{dest.front(),dest.back()},0.);
    Overlaps<T> search;
    auto overlay=search.build(first.grid.region,second.grid.region,{0.,0.,shift});
    Remap<T> remap;
    auto apply=[&] {
        remap.apply(overlay,source,u.data(),target,y.data());
        gpu::check(cudaDeviceSynchronize(),"transfer");
    };
    apply();
    std::cout<<"groups="<<a<<"->"<<b<<" pairs="<<overlay.count<<" random="<<random
             <<" contact="<<overlay.contact;
    if(bench) {
        std::cout<<" remap_ms";
        for(int j=0;j<5;j++) {
            auto start=std::chrono::steady_clock::now();
            apply();
            std::cout<<" "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        }
    }
    reconstruct(source,u.data(),original.data());
    reconstruct(target,y.data(),projected.data());
    auto before=original.download(),after=projected.download();
    auto src=copy(source.domain.groups,a),dst=copy(target.domain.groups,b);
    auto mean=copy(remap.means(),b);
    Report<T> r;
    r.pattern=copy(target.domain.group,target.domain.mesh.count);
    r.y=y.download();
    auto state=u.download();
    double ep=0.,en=0.;
    for(auto q:state)for(int j=0;j<3;j++)ep+=pow(Dual(q[j]).v,2);
    for(auto q:r.y)for(int j=0;j<3;j++)en+=pow(Dual(q[j]).v,2);
    r.energy=en/ep;
    for(int j=0;j<3;j++) {
        long double total=0.,tangent=0.;
        for(int side:{0,1})for(int c=0;c<(side?b:a);c++) {
            Dual v=side?dst[c].volume:src[c].volume;
            Dual q=side?after[c].mean[j]:before[c].mean[j];
            double x=v.v*q.v,dx=v.v*q.d+v.d*q.v;
            total+=(side?1.:-1.)*x;
            tangent+=(side?1.:-1.)*dx;
            if(side) {
                Dual want=mean[c].integral[j];
                r.defect=std::max(r.defect,std::abs(Dual(mean[c].defect[j]).v));
                r.corrected=std::max(r.corrected,std::abs(want.v-x));
                r.derivative=std::max(r.derivative,std::abs(want.d-dx));
            }
        }
        r.global=std::max(r.global,std::abs(double(total)));
        r.derivative=std::max(r.derivative,std::abs(double(tangent)));
    }
    std::cout<<" energy="<<r.energy<<" raw="<<r.defect<<" corrected="<<r.corrected
             <<" global="<<r.global<<" dmean="<<r.derivative;
    if(!random || identity) {
        auto exact=random?state:reference.download();
        double l2=0.,dt=0.;
        for(std::size_t i=0;i<r.y.size();i++)for(int j=0;j<3;j++) {
            Dual x=exact[i][j],v=r.y[i][j];
            l2+=pow(x.v-v.v,2);dt+=pow(x.d-v.d,2);
        }
        std::cout<<" L2="<<sqrt(l2)<<" dL2="<<sqrt(dt);
        require(l2<1.e-17 && dt<1.e-13 && std::abs(1.-r.energy)<1.e-9,"representable transfer");
    }
    std::cout<<'\n';
    require(r.corrected<1.e-12 && r.global<1.e-11 && r.derivative<1.e-9,"mean preservation");
    if(random && !identity)require(r.defect>1.e-8 && r.energy<1.,"ineffective constraint or energy growth");
    // An exposed part of the domain without a donor is a hard error.
    if(!random && !bench) {
        auto gap=search.build(first.grid.region,second.grid.region,{0.,0.,T(.27)});
        bool failed=false;
        try {remap.apply(gap,source,u.data(),target,y.data());}
        catch(const std::runtime_error&){failed=true;}
        require(failed,"partial coverage accepted");
        auto z=y.download();
        for(std::size_t i=0;i<z.size();i++)for(int j=0;j<3;j++)
            require(Dual(z[i][j]).v==Dual(r.y[i][j]).v,"failed transfer changed output");
    }
    return r;
}

void constrained(bool periodic,bool uneven=false) {
    using P=octree::PeriodicAxes;
    auto wrap=periodic?P::X|P::Y:P::None;
    Point n{0.,0.,1.},delta=periodic ? Point{.087,-.151,.177}:Point{0.,0.,.177};
    LayerSpace<double> old(3,1,n,{.105,.17,.542,.625},true,wrap);
    LayerSpace<double> now(4,2,n,{.282,uneven?.474:.345,.691,.802},true,wrap);
    Advance<double> from(old.op,{.002,.0}),to(now.op,{.002,.0});
    Remap<double> remap;
    Overlaps<double> plan;
    auto map=plan.build(old.grid.region,now.grid.region,delta);
    if(periodic) {
        from.initialize(Eddy{.105},0.);
        to.transfer(from,map,remap,Eddy{.282},0.);
    } else {
        from.initialize(Profile<double>{.105,.625},0.);
        to.transfer(from,map,remap,Profile<double>{.282,.802},0.);
    }
    auto r=copy(remap.report(),1).front();
    auto length=[](Point a){return sqrt(a.x*a.x+a.y*a.y+a.z*a.z);};
    int count=now.op.space.domain.count;
    gpu::DeviceArray<double> div(np*count);
    divergence(now.op,to.velocity(),div.data());
    auto d=div.download();
    Momentum<double> rhs(now.op);
    if(periodic)rhs.boundary(Eddy{.282},0.);
    else rhs.boundary(Profile<double>{.282,.802},0.);
    auto target=copy(rhs.prescribed(),d.size());
    double gap=0.;
    for(std::size_t i=0;i<d.size();i++)gap+=pow(d[i]-target[i],2);
    std::cout<<"periodic="<<periodic<<" uneven="<<uneven<<" L2_energy="<<r.mappedEnergy<<" projected="<<r.projectedEnergy
             <<" final="<<r.finalEnergy<<" projected_gap="<<length(r.projectedGap)
             <<" corrected="<<length(r.remainingGap)<<" divergence="<<sqrt(gap)<<'\n';
    require(gap<1.e-18 && length(r.remainingGap)<1.e-10,"weak divergence or momentum after transfer");
    if(periodic) {
        if(uneven)require(length(r.projectedGap)>1.e-12,"inactive correction on variable depth cells");
        else require(length(r.projectedGap)<1.e-10,"unexpected correction on uniform wall depth");
        require(r.finalEnergy<=r.mappedEnergy+1.e-12,"periodic energy growth");
    } else {
        auto u=copy(to.velocity(),count*nodes);
        bool rejected=false;
        try {to.transfer(from,map,remap,Profile<double>{.282,.802,2.},0.);}
        catch(const std::runtime_error&){rejected=true;}
        auto after=copy(to.velocity(),count*nodes);
        require(rejected,"accepted an incompatible change in boundary momentum");
        for(std::size_t i=0;i<u.size();i++)for(int d=0;d<3;d++)
            require(u[i][d]==after[i][d],"invalid transfer changed the accepted state");
    }
}

template<class T>
std::vector<Vec<T>> periodicTransfer(Vec<T> delta) {
    using P=octree::PeriodicAxes;
    constexpr auto wrap=P::X|P::Y;
    Vec<T> n{0.,0.,1.};
    LayerSpace<T> old(3,1,n,{.105,.17,.542,.625},true,wrap);
    LayerSpace<T> now(4,2,n,{.282,.474,.691,.802},true,wrap);
    Advance<T> from(old.op,{.002,0.}),to(now.op,{.002,0.});
    from.initialize(Eddy{.105},0.);
    Overlaps<T> plan;
    Remap<T> remap;
    auto map=plan.build(old.grid.region,now.grid.region,delta);
    to.transfer(from,map,remap,Eddy{.282},0.);
    auto r=copy(remap.report(),1).front();
    for(int j=0;j<3;j++)require(std::abs(Dual(r.remainingGap[j]).d)<1.e-9,"periodic momentum tangent");
    return copy(to.velocity(),now.op.space.domain.count*nodes);
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    double q=1./sqrt(69.);
    Tangent n{q,2*q,8*q};
    test<double>(3,3,n,0.,true,true);
    test<double>(3,3,n,0.,false);
    test<double>(3,4,n,.183,true);
    auto adN=Tangent{{q,8*q},2*q,{8*q,-q}};
    test<Dual>(2,3,adN,{.114,.1},false);
    auto ad=test<Dual>(2,3,adN,{.114,.1},true);
    for(double h:{1.e-5,2.e-6}) {
        auto solve=[&](double t) {
            return test<double>(2,3,{q*(cos(t)+8.*sin(t)),2*q,q*(8.*cos(t)-sin(t))},.114+.1*t,true);
        };
        auto a=solve(-h),b=solve(h);
        require(a.pattern==ad.pattern && b.pattern==ad.pattern,"changed aggregate");
        double error=0.,ref=0.;
        for(std::size_t i=0;i<ad.y.size();i++)for(int j=0;j<3;j++) {
            double fd=(b.y[i][j]-a.y[i][j])/(2*h);
            error+=pow(fd-ad.y[i][j].d,2);ref+=pow(fd,2);
        }
        std::cout<<"h="<<h<<" du="<<sqrt(error/ref)<<'\n';
        require(error<1.e-8*ref,"transfer derivative");
    }
    if(argc>1)test<double>(8,8,n,.113,true,false,true);
    constrained(false);
    constrained(true);
    constrained(true,true);
    auto tangent=periodicTransfer<Dual>({{.087,.13},{-.151,.07},.177});
    for(double h:{1.e-5,2.e-6}) {
        auto solve=[](double t) {
            return periodicTransfer<double>({.087+.13*t,-.151+.07*t,.177});
        };
        auto a=solve(-h),b=solve(h);
        double error=0.,ref=0.;
        for(std::size_t i=0;i<a.size();i++)for(int j=0;j<3;j++) {
            double fd=(b[i][j]-a[i][j])/(2*h);
            ref+=fd*fd;error+=std::pow(fd-tangent[i][j].d,2);
        }
        std::cout<<"h="<<h<<" constrained_du="<<std::sqrt(error/ref)<<'\n';
        require(error<1.e-8*ref,"periodic transfer derivative");
    }
}
