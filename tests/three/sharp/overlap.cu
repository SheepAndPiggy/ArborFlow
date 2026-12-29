#include "regions.cuh"
#include "three/sharp/common.cuh"
#include "three/sharp/sweep.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <set>
#include <tuple>

using namespace sharp_test;
using arborflow::Dual;
namespace {
template<class T>
__global__ void testIntegral(Overlay<T> a,common::Measure<T>* measures,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<a.count)measures[i]=common::measure(a.pairs[i],a.current.slab.normal,error);
}

struct Sums {
    double v=0.,dv=0.,x[3]{},dx[3]{};
    void add(common::Measure<Dual> m,Tangent shift={}) {
        v+=m.volume.v;dv+=m.volume.d;
        for(int i=0;i<3;i++) {
            x[i]+=m.first[i].v-shift[i].v*m.volume.v;
            dx[i]+=m.first[i].d-shift[i].d*m.volume.v-shift[i].v*m.volume.d;
        }
    }
};
using Key=std::tuple<int,int,int,int,int>;
using P=octree::PeriodicAxes;

std::vector<surface::BoxD> boxes(const Region<Dual>& m,const std::vector<Piece<Dual>>& pieces) {
    auto t=m.tree;
    auto code=copy(t.codes,t.count);
    auto level=copy(t.levels,t.count);
    std::vector<surface::BoxD> b;
    for(auto& p:pieces)b.push_back(octree::cellBox(t.grid,code[p.leaf],level[p.leaf]));
    return b;
}

void check(int roots,int target,Tangent n,const std::vector<Dual>& a,const std::vector<Dual>& b,
           Tangent shift,P periodic=P::None,bool deep=false) {
    Stack<Dual> first(roots,deep?5:1,n,a,periodic),second(target,deep?4:2,n,b,periodic);
    auto one=first.region,two=second.region;
    Overlaps<Dual> plan;
    auto map=plan.build(one,two,shift);
    gpu::DeviceArray<common::Measure<Dual>> samples(map.count);
    gpu::DeviceArray<int> error(1);error.fillBytes(0);
    testIntegral<<<blocks(map.count),threads>>>(map,samples.data(),error.data());
    require(!error.download()[0],"clip common volume");
    auto measures=samples.download();
    auto src=copy(one.fluid.cells,one.fluid.count),dst=copy(two.fluid.cells,two.fluid.count);
    auto old=boxes(one,src),now=boxes(two,dst);
    auto pairs=copy(map.pairs,map.count);
    auto index=copy(map.start,dst.size()+1);
    std::vector<Sums> before(src.size()),after(dst.size());
    std::set<Key> found;
    auto wrapped=shift;
    int steps[3]{};
    double offset=0.;
    for(int i=0;i<3;i++) {
        if(one.tree.grid.isPeriodic(i)) {
            steps[i]=1;
            wrapped[i].v-=trunc(wrapped[i].v);
        }
        offset+=n[i].v*shift[i].v;
    }
    for(int k=0;k<map.count;k++) {
        auto& p=pairs[k];
        int i=p.source,j=p.target;
        require(i>=0 && i<one.fluid.count && j>=0 && j<two.fluid.count &&
                index[j]<=unsigned(k) && unsigned(k)<index[j+1],"wrong fragment range");
        require(measures[k].volume.v>0.,"nonpositive common volume");
        before[i].add(measures[k],p.shift);
        after[j].add(measures[k]);
        require(found.emplace(i,j,int(lround(p.shift.x.v-wrapped.x.v)),
                           int(lround(p.shift.y.v-wrapped.y.v)),int(lround(p.shift.z.v-wrapped.z.v))).second,
                "duplicate periodic image");
    }
    // Independent all-pairs oracle. No Morton traversal and no polygon
    // construction, only the separating planes of the two clipped boxes.
    for(int x=-steps[0];x<=steps[0];x++)for(int y=-steps[1];y<=steps[1];y++)
    for(int z=-steps[2];z<=steps[2];z++) {
        Point s{wrapped.x.v+x,wrapped.y.v+y,wrapped.z.v+z};
        for(int i=0;i<one.fluid.count;i++)for(int j=0;j<two.fluid.count;j++) {
            double lo=0.,hi=0.;
            bool valid=true;
            for(int d=0;d<3;d++) {
                double u=std::max(old[i].lo[d]+s[d],now[j].lo[d]);
                double v=std::min(old[i].hi[d]+s[d],now[j].hi[d]);
                if(u>=v) {valid=false;break;}
                lo+=n[d].v*(n[d].v<0.?v:u);
                hi+=n[d].v*(n[d].v<0.?u:v);
            }
            if(!valid)continue;
            int u=src[i].layer,v=dst[j].layer;
            hi=std::min({hi,a[u+1].v+offset,b[v+1].v});
            lo=std::max({lo,a[u].v+offset,b[v].v});
            if(hi-lo>1.e-14)require(found.erase({i,j,x,y,z})==1,"missing common fragment");
        }
    }
    require(found.empty(),"unexpected common fragment");
    double ev=0.,dx=0.,dv=0.,ex=0.;
    auto verify=[&](const auto& list,const auto& sums) {
        for(std::size_t i=0;i<list.size();i++) {
            auto v=list[i].volume;
            ev=std::max(ev,std::abs(v.v-sums[i].v));
            dv=std::max(dv,std::abs(v.d-sums[i].dv));
            for(int d=0;d<3;d++) {
                auto x=list[i].centre[d];
                ex=std::max(ex,std::abs(x.v*v.v-sums[i].x[d]));
                dx=std::max(dx,std::abs(x.d*v.v+x.v*v.d-sums[i].dx[d]));
            }
        }
    };
    verify(src,before);verify(dst,after);
    std::cout<<"old="<<src.size()<<" new="<<dst.size()<<" pairs="<<map.count
             <<" event="<<map.contact<<" volume="<<ev<<" first="<<ex<<" dv="<<dv<<" dx="<<dx<<'\n';
    require(ev<2.e-13 && ex<2.e-13,"common refinement coverage");
    if(!map.contact)require(dv<2.e-12 && dx<2.e-12,"common refinement tangent");
}

void benchmark() {
    double q=1./std::sqrt(69.);
    Point n{q,2.*q,8.*q};
    std::vector<double> lower{.417,.455,.519,.623,.672,.714},upper=lower;
    for(auto& x:upper)x+=.0137*n.z;
    Stack<double> a(32,1,n,lower),b(32,2,n,upper);
    Overlaps<double> plan;
    auto overlay=plan.build(a.region,b.region,{0.,0.,.0137});
    std::cout<<"source="<<overlay.old.fluid.count<<" target="<<overlay.current.fluid.count
             <<" pairs="<<overlay.count<<" ms";
    for(int i=0;i<7;i++) {
        auto t=std::chrono::steady_clock::now();
        for(int k=0;k<10;k++)plan.build(a.region,b.region,{0.,0.,.0137});
        gpu::check(cudaDeviceSynchronize(),"time overlaps");
        std::cout<<" "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/10.;
    }
    std::cout<<'\n';
}

void swept(Tangent n,const std::vector<Dual>& old,const std::vector<Dual>& next) {
    Stack<Dual> grid(5,1,n,old);
    auto a=grid.region;
    gpu::DeviceArray<Dual> edges;
    edges.upload(next);
    SlabMesh<Dual> mesh;
    Slab<Dual> s{n,edges.data(),int(next.size()-1)};
    Region<Dual> b{a.tree,s,mesh.build(a.tree,grid.patches.build(a.tree),s)};
    Sweep<Dual> sweep;
    auto delta=copy(sweep.build(a,b),a.tree.count);
    std::vector<Sums> total(a.tree.count);
    for(auto domain:{a,b}) {
        double sign=domain.fluid.cells==a.fluid.cells ? -1.:1.;
        for(auto& p:copy(domain.fluid.cells,domain.fluid.count)) {
            auto& t=total[p.leaf];
            auto v=p.volume;
            t.v+=sign*v.v;t.dv+=sign*v.d;
            for(int k=0;k<3;k++) {
                auto x=p.centre[k];
                t.x[k]+=sign*v.v*x.v;
                t.dx[k]+=sign*(v.d*x.v+v.v*x.d);
            }
        }
    }
    double volume=0.,moment=0.,derivative=0.;
    for(unsigned j=0;j<a.tree.count;j++) {
        volume=std::max(volume,std::abs(delta[j].volume.v-total[j].v));
        derivative=std::max(derivative,std::abs(delta[j].volume.d-total[j].dv));
        for(int k=0;k<3;k++) {
            auto x=delta[j].first[k];
            moment=std::max(moment,std::abs(x.v-total[j].x[k]));
            derivative=std::max(derivative,std::abs(x.d-total[j].dx[k]));
        }
    }
    std::cout<<"leaves="<<a.tree.count<<" gcl="<<volume<<" first="<<moment<<" tangent="<<derivative<<'\n';
    require(volume<1.e-13 && moment<1.e-13 && derivative<1.e-12,"swept volume balance");
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(8);
    double q=1./sqrt(69.);
    Tangent n{{q,8*q},2*q,{8*q,-q}};
    std::vector<Dual> a{{.417,.04},{.491,.03},{.663,.01},{.714,-.03}};
    check(4,4,n,a,{{.417,.04},{.456,-.12},{.557,.2},{.64,-.03},{.714,-.03}},{});
    for(int r:{2,3,4})for(double d:{.0137,.111,.191}) {
        double delta=d*8*q,rate=(8*.1-d)*q;
        auto b=a;
        for(auto& z:b){z.v+=delta;z.d+=rate;}
        check(r,4,n,a,b,{0.,0.,{d,.1}});
    }
    check(3,3,{0.,0.,1.},{.031,.1,.29,.398},{{.552,.08},{.621,.08},{.811,.08},{.919,.08}},
          {{1.163,.01},{-.307,.1},{.521,.08}},P::X|P::Y);
    check(4,4,{0.,1.,0.},{.125,.25,.375,.5},{.375,.5,.625,.75},{0.,.25,0.});
    check(2,3,{0.,0.,1.},{.12,.21,.54,.68},{{.027,-.1},{.188,.1},{.587,-.1}},
          {0.,0.,{-.093,-.1}},P::None,true);
    swept(n,a,{{.363,-.06},{.578,.02},{.786,.1}});
    swept(n,a,{{.417,.1},{.578,.2},{.714,.09}});
    swept({0.,1.,0.},{.1,.3,.5},{.5,.7,.9});
    swept({0.,0.,-1.},{-.87,-.56,-.42},{{-.53,.17},-.27,{-.01,.2}});
    if(argc>1)benchmark();
}
