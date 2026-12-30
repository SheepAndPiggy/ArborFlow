#include "ring_fixture.cuh"
#include "three/sharp/common.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>
#include <set>
#include <tuple>

using namespace sharp_test;
using arborflow::Dual;
namespace {
using Measure=common::Measure<Dual>;
__global__ void integrate(Overlay<Dual> map,Measure* out,int* error) {
    int i=blockIdx.x,k=threadIdx.x,d=map.current.fluid.axis;
    Measure total{};
    for(auto j=map.tileStart[i];j<map.tileStart[i+1];j++) {
        auto& tile=map.tiles[j];
        auto q=radial::sample(tile,map.current.rings,{},k);
        auto volume=q.weight*(tile.z1-tile.z0);
        if(tile.face!=i || !(value(volume)>0. && isfinite(tangent(volume))))atomicOr(error,1);
        q.x[d]=.5*(tile.z0+tile.z1);
        total.volume=total.volume+volume;
        total.first=total.first+q.x*volume;
    }
    extern __shared__ double buf[];
    auto a=reinterpret_cast<Measure*>(buf);
    a[k]=total;
    for(int n=TriangleRule::count/2;n;n/=2) {
        __syncthreads();
        if(k<n) {
            total.volume=total.volume+a[k+n].volume;
            total.first=total.first+a[k+n].first;
            a[k]=total;
        }
    }
    if(!k)out[i]=total;
}

struct Sums {
    double v=0.,dv=0.,m[3]{},dm[3]{};
    void add(Measure a,Tangent shift={}) {
        v+=a.volume.v;dv+=a.volume.d;
        for(int j=0;j<3;j++) {
            m[j]+=a.first[j].v-shift[j].v*a.volume.v;
            dm[j]+=a.first[j].d-shift[j].d*a.volume.v-shift[j].v*a.volume.d;
        }
    }
};
auto boxes(const Region<Dual>& r,const std::vector<Piece<Dual>>& cells) {
    auto tree=r.tree;
    auto codes=copy(tree.codes,tree.count);
    auto levels=copy(tree.levels,tree.count);
    std::vector<surface::BoxD> result;
    for(auto& p:cells)result.push_back(octree::cellBox(tree.grid,codes[p.leaf],levels[p.leaf]));
    return result;
}

void check(int axis,int roots,bool move,bool changing,bool device,bool touches=false) {
    Dual inner{.18523,.002},outer{.4067,-.003};
    std::vector<Dual> a{inner,{.2289,.03},{.374,-.02},outer};
    std::vector<Dual> b{inner,{.201,-.01},{.274,.02},{.328,.01},{.381,-.04},outer};
    int u=(axis+1)%3,v=(axis+2)%3;
    Tangent shift{};
    if(move) {
        shift[u]={.0513,.014};shift[v]={-.0251,-.011};shift[axis]={axis==1?-1.137:1.137,.013};
    }
    // At x=.4683 the outer circle touches the grid line x=7/8.
    Dual x{touches?.4683:.4681,.005},y{.4973,-.006};
    Annulus<Dual> src(8,axis,x,y,a,true,2,true);
    Annulus<Dual> dst(roots,axis,{x.v+shift[u].v,x.d+shift[u].d},{y.v+shift[v].v,y.d+shift[v].d},
                      changing?b:a,move,move?3:2,true);
    auto from=src.region(),to=dst.region();
    if(!move && !changing)to=from;
    Overlaps<Dual> plan;
    gpu::DeviceArray<Tangent> direction(1);
    direction.upload({shift});
    auto map=device?plan.buildDevice(from,to,direction.data()):plan.build(from,to,shift);
    gpu::DeviceArray<Measure> data(map.count);
    gpu::DeviceArray<int> error(1);error.fillBytes(0);
    constexpr int n=TriangleRule::count;
    integrate<<<map.count,n,n*sizeof(Measure)>>>(map,data.data(),error.data());
    gpu::check(cudaGetLastError(),"integrate common annular sections");
    require(!error.download()[0],"invalid tile or intersection weight");
    auto measures=data.download();
    auto old=copy(from.fluid.cells,from.fluid.count),now=copy(to.fluid.cells,to.fluid.count);
    auto first=copy(map.start,now.size()+1);
    auto pairs=copy(map.pairs,map.count);
    std::vector<Sums> before(old.size()),after(now.size());
    std::set<std::tuple<int,int,int>> found;
    auto axial=shift[axis].v-std::trunc(shift[axis].v);
    for(int i=0;i<map.count;i++) {
        auto& e=pairs[i];
        require(first[e.target]<=Offset(i) && Offset(i)<first[e.target+1],"pair order");
        require(measures[i].volume.v>0.,"empty intersection");
        before[e.source].add(measures[i],e.shift);
        after[e.target].add(measures[i]);
        int image=int(std::lround(e.shift[axis].v-axial));
        require(found.emplace(e.source,e.target,image).second,"duplicate intersection");
    }

    // Independent all-pairs test. Project the common rectangle onto
    // squared radius, without sorting angles or traversing the tree.
    auto source=boxes(from,old),target=boxes(to,now);
    auto& end=changing?b:a;
    for(int i=0;i<from.fluid.count;i++)for(int j=0;j<to.fluid.count;j++) {
        int l=old[i].layer,k=now[j].layer;
        double lo=std::max(a[l].v,end[k].v),hi=std::min(a[l+1].v,end[k+1].v);
        if(hi<=lo)continue;
        double near2=0.,far2=0.;
        for(int d:{u,v}) {
            double c=to.rings.centre[d].v;
            double f=std::max(source[i].lo[d]+shift[d].v,target[j].lo[d])-c;
            double g=std::min(source[i].hi[d]+shift[d].v,target[j].hi[d])-c;
            if(g<=f){near2=1.;break;}
            near2+=f*g>0.?std::min(f*f,g*g):0.;
            far2+=std::max(f*f,g*g);
        }
        if(near2>=hi*hi || far2<=lo*lo)continue;
        for(int h=-1;h<=1;h++) {
            double f=std::max(source[i].lo[axis]+axial+h,target[j].lo[axis]);
            double g=std::min(source[i].hi[axis]+axial+h,target[j].hi[axis]);
            if(g>f)require(found.erase({i,j,h})==1,"missing cylindrical intersection");
        }
    }
    require(found.empty(),"spurious cylindrical intersection");
    double ev=0.,em=0.,dv=0.,dm=0.;
    auto audit=[&](const auto& reference,const auto& computed) {
        for(std::size_t i=0;i<reference.size();i++) {
            auto w=reference[i].volume;
            ev=std::max(ev,std::abs(w.v-computed[i].v));
            dv=std::max(dv,std::abs(w.d-computed[i].dv));
            for(int j=0;j<3;j++) {
                auto p=reference[i].centre[j];
                em=std::max(em,std::abs(w.v*p.v-computed[i].m[j]));
                dm=std::max(dm,std::abs(w.v*p.d+w.d*p.v-computed[i].dm[j]));
            }
        }
    };
    audit(old,before);audit(now,after);
    std::cout<<"axis="<<axis<<" old="<<old.size()<<" new="<<now.size()<<" pairs="<<map.count
             <<" splits="<<src.split<<","<<dst.split
             <<" contact="<<map.contact<<" volume="<<ev<<" moment="<<em<<" dv="<<dv<<" dm="<<dm<<'\n';
    require(map.contact==touches,"unexpected annular contact status");
    require(src.split==4,"unexpected disconnected leaf refinement");
    require(ev<2.e-13 && em<2.e-13,"annular volume coverage");
    require(dv<2.e-12 && dm<2.e-12,"annular transfer tangent");
    if(move) {
        bool rejected=false;
        shift[u].v+=.002;
        try {plan.build(from,to,shift);} catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"inconsistent frame shift accepted");
    } else if(changing) {
        // A rigid transfer cannot silently drop a moving physical wall.
        b.back().v-=.001;
        Annulus<Dual> narrower(roots,axis,x,y,b,false,2,true);
        bool rejected=false;
        try {plan.build(from,narrower.region(),shift);} catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"incompatible physical radii accepted");
    }
}
}

int main() {
    std::cout<<std::unitbuf<<std::setprecision(9);
    check(2,8,false,false,false,true);
    check(2,8,false,false,false);
    check(0,8,false,true,false);
    for(int axis:{0,1,2})check(axis,9,true,true,axis!=1);
}
