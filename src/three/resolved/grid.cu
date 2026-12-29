#include "grid.cuh"
#include <ArborMesh3D.hpp>
#include <cmath>
#include <climits>
#include <stdexcept>

namespace arborflow::three::resolved {
namespace {
__global__ void selectBand(octree::OcTreeDeviceView tree,int band,std::uint8_t* split) {
    unsigned c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=tree.count) return;
    unsigned y=morton::compactBits(tree.codes[c]>>1)/octree::unitsPerRoot(tree.grid);
    split[c]=y<unsigned(band) || tree.grid.rootCount[1]-y<=unsigned(band);
}
__global__ void metrics(Layout l,Layer* layers) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=l.layers()) return;
    int nf=l.fineLayers();
    bool fine=id<2*nf;
    int j=fine ? id%nf : (id-2*nf)%l.core;
    bool upper=fine ? id>=nf : id>=2*nf+l.core;
    double hc=l.outerHeight(),width=hc*l.band;
    double base,dy;
    if(fine) {
        double a=log(l.ratio);
        double first=width*(a==0 ? 1./nf : expm1(a)/expm1(nf*a));
        dy=first*exp(j*a);
        double d=a==0 ? width*j/nf : width*expm1(j*a)/expm1(nf*a);
        base=upper ? 2.-d-dy : d;
    } else {
        dy=hc;
        base=upper ? 1.+j*hc : 1.-(j+1)*hc;
    }
    int nx=l.nx*(1+fine),nz=l.nz*(1+fine);
    double dx=l.lx/nx,dz=l.lz/nz,vol=dx*dy*dz;
    int first=fine ? 4*l.plane()*id : l.split()+l.plane()*(id-2*nf);
    layers[id]={first,nx,nz,(fine && !j) ? (upper?1:-1) : 0,base,
                {dx,dy,dz},{1./dx,1./dy,1./dz},vol,cbrt(vol)};
}

// The packed order is required by the horizontal transforms. Build it
// from Morton coordinates, independently of leaf enumeration order.
__device__ int element(Layout l,octree::OcTreeDeviceView tree,int c,int sub) {
    bool fine=tree.levels[c]==2;
    unsigned x,y,z;
    morton::decode(tree.codes[c],x,y,z);
    unsigned h=octree::cellUnits(tree.grid,tree.levels[c]);
    x/=h; y/=h; z/=h;
    int half=(l.band+l.core)*(1+fine);
    bool upper=int(y)>=half;
    int j=upper ? 2*half-1-int(y) : int(y);
    if(fine) {
        int layer=upper ? l.fineLayers()+j*l.pieces+l.pieces-1-sub : j*l.pieces+sub;
        return layer*4*l.plane()+z*(2*l.nx)+x;
    }
    return l.split()+((1+int(upper))*l.core-1-(j-l.band))*l.plane()+z*l.nx+x;
}

__global__ void connect(Layout l,mesh3d::DeviceMesh3D g,Face* faces,int* mortars,unsigned* errors) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    auto tree=g.view.tree;
    if(unsigned(c)>=tree.count) return;
    int pieces=tree.levels[c]==2 ? l.pieces : 1;
    constexpr int sides[]={4,2,1,3,0,5};
    for(int f=0;f<6;f++) {
        bool vertical=f/2==1;
        auto adj=g.adjacent(c,sides[f]);
        bool wall=adj.boundary==mesh3d::Boundary::Domain;
        if((wall && !vertical) || (!wall && adj.count!=1 && adj.count!=4)) {
            atomicOr(errors,1u);
            return;
        }
        for(int sub=0;sub<pieces;sub++) {
            int row=element(l,tree,c,sub);
            int offset=sub+2*(f%2)-1;
            Face face{{-1,-1,-1,-1},-1,-1};
            if(vertical && offset>=0 && offset<pieces) {
                face.neighbor[0]=element(l,tree,c,offset);
            } else if(wall) {
                face.piece=plate;
            } else {
                if(adj.count==4) face.piece=4;
                else if(tree.levels[adj.cells[0].cell]<tree.levels[c]) face.piece=adj.coarseQuadrant;
                for(unsigned q=0;q<adj.count;q++) {
                    int other=adj.cells[q].cell;
                    int slice=vertical ? (f%2 || tree.levels[other]==1 ? 0 : l.pieces-1) : sub;
                    face.neighbor[q]=element(l,tree,other,slice);
                }
                if(face.piece>=0) {
                    if(!vertical) { atomicOr(errors,2u); return; }
                    int coarse=face.piece==4 ? row : face.neighbor[0];
                    int half=(coarse-l.split())/(l.plane()*l.core);
                    face.mortar=half*l.plane()+(coarse-l.split())%l.plane();
                    if(face.piece==4) mortars[face.mortar]=6*row+f;
                }
            }
            faces[6*row+f]=face;
        }
    }
}
} // namespace

void Layout::validate() const {
    if(nx<2 || nz<2 || core<1 || band<1 || pieces<1 ||
       nx>4096 || nz>4096 || core>512 || band>128 || pieces>64 ||
       !(ratio>=1. && std::isfinite(ratio) && fineLayers()*std::log(ratio)<20. &&
         lx>0 && lz>0 && std::isfinite(lx*lz) && lx*lz>0) ||
       1LL*nx*nz*(8*fineLayers()+2*core)>INT_MAX/64)
        throw std::invalid_argument("invalid resolved channel dimensions or stretch");
}

ChannelGrid::ChannelGrid(Layout l) : layout_(l) {
    l.validate();
    int ny=2*(l.core+l.band);
    octree::OcTreeData tree({{0,0,0},{l.lx,2,l.lz}},
                            {std::nextafter(l.lx/l.nx,0.),std::nextafter(2./ny,0.),std::nextafter(l.lz/l.nz,0.)},
                            octree::PeriodicAxes::X|octree::PeriodicAxes::Z);
    auto t=tree.deviceView();
    if(t.grid.rootCount[0]!=unsigned(l.nx) || t.grid.rootCount[1]!=unsigned(ny) ||
       t.grid.rootCount[2]!=unsigned(l.nz)) throw std::runtime_error("unexpected channel root lattice");
    gpu::DeviceArray<std::uint8_t> marks(t.count);
    selectBand<<<blocks(t.count),threads>>>(t,l.band,marks.data());
    gpu::check(cudaGetLastError(),"select channel wall layers");
    tree.splitLeaves(marks.data());
    if(tree.deviceView().count!=unsigned(l.leaves())) throw std::runtime_error("channel leaf count");
    gpu::DeviceArray<unsigned> anchors,errors(1);
    auto mesh=mesh3d::ibmMesh(tree.deviceView(),anchors);
    faces_.resizeDiscard(6*l.count());
    mortars_.resizeDiscard(2*l.plane());
    layers_.resizeDiscard(l.layers());
    errors.fillBytes(0);
    metrics<<<blocks(l.layers()),threads>>>(l,layers_.data());
    connect<<<blocks(l.leaves()),threads>>>(l,mesh,faces_.data(),mortars_.data(),errors.data());
    gpu::check(cudaGetLastError(),"pack channel sublayers");
    if(errors.download()[0]) throw std::runtime_error("inconsistent channel faces");
}

Mesh ChannelGrid::view() const {
    Grid g{};
    g.count=layout_.count();
    g.faces=faces_.data();
    g.mortars=mortars_.data();
    g.mortarCount=int(mortars_.size());
    return {layout_,g,layers_.data()};
}
} // namespace arborflow::three::resolved
