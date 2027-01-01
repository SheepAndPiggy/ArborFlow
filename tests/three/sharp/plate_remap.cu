#include "plate_fixture.cuh"
#include "three/sharp/advance.cuh"
#include "three/sharp/common.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>

using namespace sharp_test;
namespace {
template<class T> struct Profile {
    T level;
    __device__ Vec<T> velocity(Vec<T> p,double) const {
        T d=p.z-level;
        // One-sided derivatives differ. The trace is zero on the
        // physical plate and continuous over the two openings.
        return {d*(value(d)>0.?.31:-.72),d*(.45+.13*p.x),0.};
    }
};

template<class T>
__global__ void inspect(Overlay<T> map,common::Measure<T>* both,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<map.count) {
        auto& p=map.pairs[i];
        both[i]=common::measure(p,map.current.slab.normal,error,map.current.plate);
    }
}

// The first upper layer ends one ulp below y=.5. Translating by
// .125 rounds that limit to exactly .625 in world coordinates.
struct Span {
    double wall;
    __device__ Point velocity(Point p,double) const {
        double d=fabs(p.z-wall);
        return {0.,d*(1.-d),0.};
    }
};
struct Thin {
    gpu::DeviceArray<double> cut;
    PlateMesh<double> mesh;
    Aggregates<double> ag;
    ModalSpace<double> modal;
    arborflow::three::sharp::Gradient<double> grad;
    Region<double> region;
    Coupling<double> op;
    Span profile;
    Thin(octree::OcTreeDeviceView tree,mesh3d::FacePatchView3D patches,int sign,double offset) {
        std::vector<double> h{-2.,.25,.375,.4375,std::nextafter(.5,0.),.6875,3.};
        for(auto& x:h)x=sign*(x+offset);
        if(sign<0)std::reverse(h.begin(),h.end());
        cut.upload(h);
        profile={h[3]};
        Slab<double> s{{0.,double(sign),0.},cut.data(),6};
        Plate<double> p{3,{1.,0.,0.},.25,.75};
        auto m=mesh.build(tree,patches,s,p);
        region={tree,s,m,{},p};
        op=grad.build(modal.build(ag.build(tree,s,m,.2),s,p.tangent,0,true),true);
    }
};

void tiny(Thin& a,Thin& b,double displacement) {
    Overlaps<double> join;
    auto map=join.build(a.region,b.region,{0.,displacement,0.});
    auto pairs=copy(map.pairs,map.count);
    gpu::DeviceArray<common::Measure<double>> measures(map.count);
    gpu::DeviceArray<int> err(1);err.fillBytes(0);
    inspect<<<blocks(map.count),threads>>>(map,measures.data(),err.data());
    auto values=measures.download();
    require(!err.download()[0],"invalid translated intersection");
    int slivers=0;
    double peak=0.;
    for(bool old:{false,true}) {
        auto m=old?a.region.fluid:b.region.fluid;
        auto pieces=copy(m.cells,m.count);
        std::vector<common::Measure<double>> sums(m.count);
        for(int i=0;i<map.count;i++) {
            auto& pair=pairs[i];
            auto& z=sums.at(old?pair.source:pair.target);
            auto q=values[i];
            require(q.volume>0.,"nonpositive translated overlap");
            z.volume+=q.volume;
            for(int j=0;j<3;j++)z.first[j]+=q.first[j]-(old?pair.shift[j]*q.volume:0.);
        }
        for(int i=0;i<m.count;i++) {
            auto& p=pieces[i];
            if(p.volume<1.e-16)slivers++;
            peak=std::max(peak,std::abs(sums[i].volume/p.volume-1.));
            for(int j=0;j<3;j++)
                peak=std::max(peak,std::abs(sums[i].first[j]/p.volume-p.centre[j]));
        }
    }
    std::cout<<"displacement="<<displacement<<" slivers="<<slivers<<" relative="<<peak<<'\n';
    require(slivers>0 && peak<1.e-11,"rounded away a one-ulp layer");
    Remap<double> transfer;
    Advance<double> source(a.op,{.001,0.}),target(b.op,{.001,0.}),direct(b.op,{.001,0.});
    source.initialize(a.profile,0.);
    direct.initialize(b.profile,0.);
    target.transfer(source,map,transfer,b.profile,0.);
    auto n=b.op.space.domain.count*nodes;
    auto x=copy(target.velocity(),n),y=copy(direct.velocity(),n);
    double e=0.;
    for(int i=0;i<n;i++)for(int j=0;j<3;j++)e+=std::pow(x[i][j]-y[i][j],2);
    require(e<1.e-18,"thin fragment field transfer");
}

void translation() {
    using namespace octree;
    OcTreeData grid({{0,0,0},{1,1,1}},{.25,.25,.5},PeriodicAxes::Y|PeriodicAxes::Z);
    auto tree=grid.deviceView();
    mesh3d::FacePatches3D faces;
    auto patches=faces.build(tree);
    for(int sign:{1,-1}) {
        Thin old(tree,patches,sign,0.),now(tree,patches,sign,.125);
        tiny(old,now,.125);
        tiny(now,old,-.125);
    }
}

template<class T> struct State {
    PlateGrid<T> grid;
    Aggregates<T> ag;
    ModalSpace<T> modal;
    arborflow::three::sharp::Gradient<T> matrix;
    Coupling<T> op;
    State(int n,int axis,double angle,double off,double chord,double band,bool skew)
        :grid(n,axis,angle,off,chord,1,band,0.,skew) {
        auto m=ag.build(grid.tree.deviceView(),grid.layers,grid.fluid,.19);
        op=matrix.build(modal.build(m,grid.layers,grid.plate.tangent,0,true),true);
    }
    Region<T> region() {
        return {grid.tree.deviceView(),grid.layers,grid.fluid,{},grid.plate};
    }
};

template<class T>
void check(State<T>& donor,State<T>& receiver) {
    using Clock=std::chrono::steady_clock;
    auto a=donor.region(),b=receiver.region();
    Profile<T> profile{donor.grid.level};
    Advance<T> old(donor.op,{.001,0.}),exact(receiver.op,{.001,0.}),current(receiver.op,{.001,0.});
    old.initialize(profile,0.);
    exact.initialize(profile,0.);
    Remap<T> transfer;
    Overlaps<T> plan;
    auto start=Clock::now();
    auto map=plan.build(a,b,{});
    gpu::check(cudaDeviceSynchronize(),"build plate overlay");
    auto mid=Clock::now();
    current.transfer(old,map,transfer,profile,0.);
    gpu::check(cudaDeviceSynchronize(),"transfer plate field");
    auto end=Clock::now();
    auto pairs=copy(map.pairs,map.count);
    gpu::DeviceArray<common::Measure<T>> measure(map.count);
    gpu::DeviceArray<int> err(1);err.fillBytes(0);
    inspect<<<blocks(map.count),threads>>>(map,measure.data(),err.data());
    auto values=measure.download();
    require(!err.download()[0],"invalid common polyhedron");
    int clipped=0;
    double coverage=0.,sensitivity=0.;
    for(bool source:{true,false}) {
        auto m=source?a.fluid:b.fluid;
        auto pieces=copy(m.cells,m.count);
        std::vector<common::Measure<Dual>> sums(m.count);
        for(int j=0;j<map.count;j++) {
            auto& p=pairs[j];
            if(source && p.strip>=0)clipped++;
            auto& y=sums.at(source?p.source:p.target);
            auto x=values[j];
            require(Dual(x.volume).v>0.,"nonpositive plate overlap");
            y.volume.v+=Dual(x.volume).v;y.volume.d+=Dual(x.volume).d;
            for(int k=0;k<3;k++) {
                y.first[k].v+=Dual(x.first[k]).v;
                y.first[k].d+=Dual(x.first[k]).d;
            }
        }
        for(int i=0;i<m.count;i++) {
            auto& y=sums[i];
            Dual v=pieces[i].volume;
            coverage=std::max(coverage,std::abs(y.volume.v-v.v));
            sensitivity=std::max(sensitivity,std::abs(y.volume.d-v.d));
            for(int k=0;k<3;k++) {
                Dual u=pieces[i].centre[k];
                coverage=std::max(coverage,std::abs(y.first[k].v-v.v*u.v));
                sensitivity=std::max(sensitivity,std::abs(y.first[k].d-v.v*u.d-v.d*u.v));
            }
        }
    }
    auto n=receiver.op.space.domain.count*nodes;
    auto truth=copy(exact.velocity(),n),solved=copy(current.velocity(),n);
    double error=0.,gradient=0.;
    for(int i=0;i<n;i++)for(int k=0;k<3;k++) {
        Dual x=truth[i][k],y=solved[i][k];
        error+=std::pow(x.v-y.v,2);
        gradient+=std::pow(x.d-y.d,2);
    }
    std::cout<<"pieces="<<a.fluid.count<<"->"<<b.fluid.count<<" pairs="<<map.count
             <<" chord="<<clipped<<" contact="<<map.contact<<" coverage="<<coverage
             <<" tangent="<<sensitivity<<" field="<<sqrt(error)<<" dfield="<<sqrt(gradient)
             <<" overlap_ms="<<std::chrono::duration<double,std::milli>(mid-start).count()
             <<" transfer_ms="<<std::chrono::duration<double,std::milli>(end-mid).count()<<'\n';
    require(coverage<1.e-12 && error<1.e-17,"one-sided field or common volumes");
    if constexpr(std::is_same_v<T,Dual>)
        require(clipped && !map.contact && sensitivity<1.e-11 && gradient<1.e-14,"plate derivative");
    auto bad=b;
    bad.plate.end=.95;
    bool rejected=false;
    try {plan.build(a,bad,{});}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"unequal chord accepted");
}

template<class T>
void run(int axis,bool skew,double angle,double offset,double length) {
    State<T> coarse(4,axis,angle,offset,length,.041,skew);
    State<T> fine(5,axis,angle,offset,length,.029,skew);
    check(coarse,fine);
    check(fine,coarse);
}
}

int main() {
    std::cout<<std::setprecision(9)<<std::unitbuf;
    translation();
    run<double>(2,false,0.,0.,.5);
    run<Dual>(2,false,.371,.0137,.467);
    run<Dual>(1,true,.371,.0137,.467);
}
