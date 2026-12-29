#include "three/sharp/groups.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <random>
#include <vector>

using namespace arborflow::three;
using namespace arborflow::three::sharp;
using arborflow::Dual;
namespace {
__global__ void mark(octree::OcTreeDeviceView tree,std::uint8_t* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(unsigned(i)<tree.count) {
        auto b=octree::cellBox(tree.grid,tree.codes[i],tree.levels[i]);
        out[i]=(b.lo[1]<.25 || b.lo[2]>.68) && b.lo[0]<.67;
    }
}
template<class T> std::vector<T> copy(const T* p,int n) {
    std::vector<T> data(n);
    if(n)gpu::check(cudaMemcpy(data.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost),"geometry audit");
    return data;
}

// Independent clipped unit cube integral. Reflect negative axes then
// use inclusion-exclusion of translated simplices for the upper limits.
struct Measures {long double v=0,area=0,m[3]{};};

void groups(Partition<double> p,const std::vector<Piece<double>>& cells,
            const std::vector<Facet<double>>& faces) {
    auto members=copy(p.member,p.mesh.count);
    auto owner=copy(p.group,p.mesh.count);
    auto blocks=copy(p.groups,p.count);
    std::vector<bool> used(p.mesh.count);
    for(int i=0;i<p.count;i++) {
        auto& a=blocks[i];
        std::vector<int> queue{a.root};
        std::vector<bool> connected(p.mesh.count);
        connected[a.root]=true;
        for(std::size_t j=0;j<queue.size();j++) {
            const auto& c=cells.at(queue[j]);
            for(int k=0;k<c.count;k++) {
                const auto& f=faces.at(std::abs(c.face[k])-1);
                int peer=c.face[k]>0?f.right:f.left;
                if(peer<0 || owner[peer]!=i || connected[peer] ||
                   f.shift.x || f.shift.y || f.shift.z)continue;
                connected[peer]=true; queue.push_back(peer);
            }
        }
        require(int(queue.size())==a.count,"disconnected group");
        Measures sum;
        for(int j=0;j<a.count;j++) {
            int k=members.at(a.first+j);
            auto& c=cells.at(k);
            require(!used[k] && connected[k] && owner[k]==i &&
                    c.layer==cells[a.root].layer,"duplicate or cross-layer aggregation");
            used[k]=true;
            sum.v+=c.volume;
            for(int d=0;d<3;d++)sum.m[d]+=c.volume*c.centre[d];
        }
        closeTo(a.volume,sum.v,1.e-13,"aggregate volume");
        for(int d=0;d<3;d++)closeTo(a.centre[d]*a.volume,sum.m[d],1.e-13,"aggregate moment");
    }
    require(std::all_of(used.begin(),used.end(),[](bool b){return b;}),"lost piece");
}
Measures cumulative(Point n,double level) {
    long double a[3],scale=1;
    int dim=0,bits=0;
    for(int k=0;k<3;k++) {
        if(n[k]<0.)level-=n[k];
        a[k]=std::abs(n[k]);
        if(a[k]>0.) {scale*=a[k]*(++dim);bits|=1<<k;}
    }
    Measures q;
    for(int mask=0;mask<8;mask++)if(!(mask&~bits)) {
        long double z=level,sign=1;
        for(int k=0;k<3;k++)if(mask&(1<<k)){z-=a[k];sign=-sign;}
        if(z<=0)continue;
        auto vol=sign*std::pow(z,dim)/scale;
        q.v+=vol;q.area+=vol*dim/z;
        for(int k=0;k<3;k++) {
            auto x=a[k]>0 ? ((mask>>k)&1)+z/(a[k]*(dim+1)) : .5L;
            q.m[k]+=vol*(n[k]>=0 ? x:1-x);
        }
    }
    return q;
}

void check(int roots,octree::PeriodicAxes periodic,Point n,std::vector<double> edges,
           bool contact,bool expectSmall=false) {
    octree::OcTreeData tree({{0,0,0},{1,1,1}},{1./roots,1./roots,1./roots},periodic);
    auto g=tree.deviceView();
    gpu::DeviceArray<std::uint8_t> split(g.count);
    if(roots>1) {
        mark<<<blocks(g.count),threads>>>(g,split.data());
        tree.splitLeaves(split.data());
    }
    tree.balance();
    g=tree.deviceView();
    mesh3d::FacePatches3D patches;
    auto table=patches.build(g);
    int L=int(edges.size())-1;
    SlabMesh<double> primal;
    SlabMesh<Dual> active;
    gpu::DeviceArray<double> planes;
    planes.upload(edges);
    auto mesh=primal.build(g,table,{n,planes.data(),L});
    require(mesh.contact==contact,"contact classification");
    auto cells=copy(mesh.cells,mesh.count);
    auto faces=copy(mesh.faces,mesh.faceCount);
    Aggregates<double> aggregate;
    if(expectSmall) {
        bool rejected=false;
        try {aggregate.build(g,{n,planes.data(),L},mesh,.2,0);}
        catch(const std::runtime_error&) {rejected=true;}
        require(rejected,"tiny fragment accepted without support");
    }
    auto grouped=aggregate.build(g,{n,planes.data(),L},mesh);
    groups(grouped,cells,faces);
    if(expectSmall)require(grouped.count<mesh.count,"unmerged tiny piece");
    std::vector<int> seen(faces.size());
    std::vector<Measures> stats(L);
    long double walls[2]{};
    double defect=0,small=1;
    int hanging=0;
    auto levels=copy(g.levels,g.count);
    for(int i=0;i<mesh.count;i++) {
        auto& c=cells[i];
        auto& r=stats.at(c.layer);
        r.v+=c.volume;
        small=std::min(small,c.volume);
        double div[3]{},moment[3][3]{};
        for(int k=0;k<3;k++)r.m[k]+=c.centre[k]*c.volume;
        for(int j=0;j<c.count;j++) {
            int key=c.face[j],sign=key>0?1:-1,id=std::abs(key)-1;
            const auto& f=faces.at(id);
            require((key>0?f.left:f.right)==i && f.area>0.,"incidence");
            require(!(seen[id]&(key>0?1:2)),"duplicate side");
            seen[id]|=key>0?1:2;
            int other=sign>0?f.right:f.left;
            if(other>=0 && levels[c.leaf]!=levels[cells[other].leaf])hanging++;
            if(f.boundary==Boundary::Lower || f.boundary==Boundary::Upper) {
                bool upper=f.boundary==Boundary::Upper;
                walls[upper]+=f.area;
                for(int k=0;k<3;k++)closeTo(sign*f.normal[k],(upper?1.:-1.)*n[k],1.e-13,"wall normal");
            }
            for(int k=0;k<3;k++) {
                double a=sign*f.normal[k]*f.area;
                div[k]+=a;
                for(int d=0;d<3;d++)
                    moment[k][d]+=a*(f.centre[d]-c.centre[d]-(key<0?f.shift[d]:0.));
            }
        }
        for(int k=0;k<3;k++) {
            defect=std::max(defect,std::abs(div[k]));
            for(int d=0;d<3;d++)defect=std::max(defect,std::abs(moment[k][d]-(d==k?c.volume:0.)));
        }
    }
    for(int i=0;i<mesh.faceCount;i++)
        require(seen[i]==((faces[i].left>=0?1:0)|(faces[i].right>=0?2:0)),"unpaired face");
    require(defect<1.e-12,"local divergence theorem");
    if(roots>1)require(hanging>0,"no 2:1 interface in test");
    if(expectSmall)closeTo(small,1.e-18/(6*n.x*n.y*n.z),1.e-26,"tiny tetrahedron volume");
    else if(mesh.count)require(small>1.e-18,"spurious vertex fragment");
    for(int i=0;i<L;i++) {
        auto low=cumulative(n,edges[i]),high=cumulative(n,edges[i+1]);
        closeTo(stats[i].v,high.v-low.v,2.e-12,"layer volume");
        for(int k=0;k<3;k++)closeTo(stats[i].m[k],high.m[k]-low.m[k],2.e-12,"first moment");
        if(!i)closeTo(walls[0],edges.front()==0. && n.y==1. ? 1.:low.area,2.e-12,"lower wall area");
        if(i==L-1)closeTo(walls[1],high.area,2.e-12,"upper wall area");
    }
    if(!contact) {
        std::vector<Dual> h;
        for(double d:edges)h.push_back({d,1.});
        gpu::DeviceArray<Dual> cuts;cuts.upload(h);
        auto dual=active.build(g,table,{{n.x,n.y,n.z},cuts.data(),L});
        require(dual.count==mesh.count && dual.faceCount==mesh.faceCount && !dual.contact,"dual topology");
        auto d=copy(dual.cells,dual.count);
        Aggregates<Dual> activeGroups;
        auto ag=activeGroups.build(g,{{n.x,n.y,n.z},cuts.data(),L},dual);
        require(ag.count==grouped.count,"dual group count");
        require(copy(ag.group,dual.count)==copy(grouped.group,mesh.count),"dual aggregation");
        std::vector<double> deriv(L);
        for(int i=0;i<mesh.count;i++) {
            closeTo(d[i].volume.v,cells[i].volume,1.e-13,"primal volume");
            deriv[d[i].layer]+=d[i].volume.d;
        }
        auto dg=copy(ag.groups,ag.count);
        for(int i=0;i<L;i++) {
            double dv=0.;
            for(auto& group:dg)if(d[group.root].layer==i)dv+=group.volume.d;
            closeTo(dv,deriv[i],2.e-12,"aggregate volume tangent");
            closeTo(deriv[i],cumulative(n,edges[i+1]).area-
                    cumulative(n,edges[i]).area,2.e-10,"translated volume tangent");
        }
        if(periodic==octree::PeriodicAxes::None && n.x*n.y*n.z!=0.) {
            for(auto& x:h)x.d=0.;
            cuts.upload(h);
            auto rotated=active.build(g,table,{{{n.x,-n.y},{n.y,n.x},n.z},cuts.data(),L});
            auto dc=copy(rotated.cells,rotated.count);
            std::vector<Measures> tangent(L);
            for(auto& c:dc) {
                auto& a=tangent.at(c.layer);
                a.v+=c.volume.d;
                for(int j=0;j<3;j++)a.m[j]+=c.centre[j].d*c.volume.v+c.centre[j].v*c.volume.d;
            }
            auto integral=[&](int k,double angle) {
                double s=sin(angle),c=cos(angle);
                Point v{n.x*c-n.y*s,n.x*s+n.y*c,n.z};
                auto m=cumulative(v,edges[k+1]),l=cumulative(v,edges[k]);
                m.v-=l.v;
                for(int j=0;j<3;j++)m.m[j]-=l.m[j];
                return m;
            };
            double step=1.e-6;
            for(int i=0;i<L;i++) {
                auto a=integral(i,-step),b=integral(i,step);
                closeTo(tangent[i].v,(b.v-a.v)/(2*step),1.e-8,"rotated volume");
                for(int j=0;j<3;j++)closeTo(tangent[i].m[j],(b.m[j]-a.m[j])/(2*step),1.e-8,"rotated moment");
            }
        }
    }
    std::cout<<"leaves="<<g.count<<" pieces="<<mesh.count<<" groups="<<grouped.count
             <<" rings="<<grouped.rounds<<" faces="<<mesh.faceCount
             <<" hanging="<<hanging<<" contact="<<contact<<" min_volume="<<small
             <<" closure="<<defect<<'\n';
}

void invalid() {
    octree::OcTreeData tree({{0,0,0},{1,1,1}},{.5,.5,.5},octree::PeriodicAxes::X);
    mesh3d::FacePatches3D p;
    auto g=tree.deviceView();
    auto f=p.build(g);
    SlabMesh<double> m;
    gpu::DeviceArray<double> cuts;
    auto reject=[&](Point n,std::vector<double> values) {
        cuts.upload(values);
        try {m.build(g,f,{n,cuts.data(),int(values.size())-1});}
        catch(const std::invalid_argument&){return;}
        throw std::runtime_error("invalid plane stack accepted");
    };
    reject({1,0,0},{0.,1.});
    reject({0,0,2},{0.,1.});
    reject({0,0,1},{0.,.1,.1,.5});
    reject({0,.6,.8},{.1,.5,std::nextafter(.5,1.),.8});
    cuts.upload(std::vector<double>{1.1,1.2});
    auto view=m.build(g,f,{{0,1,0},cuts.data(),1});
    require(view.count==0 && view.faceCount==0,"empty slab");
}

void timing(int roots) {
    octree::OcTreeData tree({{0,0,0},{1,1,1}},{1./roots,1./roots,1./roots});
    auto g=tree.deviceView();
    gpu::DeviceArray<std::uint8_t> split(g.count);
    mark<<<blocks(g.count),threads>>>(g,split.data());
    tree.splitLeaves(split.data());
    tree.balance();
    g=tree.deviceView();
    mesh3d::FacePatches3D p;
    auto f=p.build(g);
    SlabMesh<double> mesh;
    gpu::DeviceArray<double> cuts;
    cuts.upload(std::vector<double>{.281,.301,.341,.871,.911,.931});
    auto build=[&](){return mesh.build(g,f,{{2./7,3./7,6./7},cuts.data(),5});};
    auto m=build();
    std::cout<<"leaves="<<g.count<<" pieces="<<m.count<<" faces="<<m.faceCount
             <<" output_bytes="<<m.count*sizeof(Piece<double>)+m.faceCount*sizeof(Facet<double>)<<" rebuild_ms";
    for(int rep=0;rep<7;rep++) {
        auto t=std::chrono::steady_clock::now();
        for(int i=0;i<10;i++)build();
        std::cout<<" "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count()/10;
    }
    std::cout<<'\n';
}
}
int main(int argc,char**) {
    using P=octree::PeriodicAxes;
    std::cout<<std::setprecision(12)<<std::unitbuf;
    invalid();
    check(1,P::X|P::Z,{0,1,0},{.1,.23,.6,.9},false);
    check(4,P::X|P::Z,{0,1,0},{0,.125,.25,.75,1},true);
    check(4,P::X|P::Z,{0,-1,0},{-.875,-.47,-.25},true);
    check(4,P::Z,{.6,.8,0},{.22,.314,.513,1.109},false);
    check(4,P::None,{2./7,-3./7,6./7},{-.321,.093,.195,.745,.939},false);
    check(4,P::None,{2./7,3./7,6./7},{.09,.3,11./14+1.e-6,1.254},false,true);
    check(4,P::None,{1./3,2./3,2./3},{.25,.5,1.,1.25},true);
    std::mt19937 rng(2901);
    std::uniform_real_distribution<double> u(.2,.9);
    for(int i=0;i<24;i++) {
        double x=u(rng),y=u(rng),z=u(rng),r=sqrt(x*x+y*y+z*z);
        Point n{x/r*(i&1?-1:1),y/r*(i&2?-1:1),z/r*(i&4?-1:1)};
        double d=.5*(n.x+n.y+n.z);
        check(4,P::None,n,{d-.35,d-.31,d-.27,d+.22,d+.33,d+.37},false);
    }
    if(argc>1)for(int n:{8,16,32})timing(n);
}
