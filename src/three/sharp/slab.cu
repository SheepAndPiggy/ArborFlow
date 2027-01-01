#include "clip.cuh"
#include <cub/device/device_scan.cuh>
#include <climits>
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
using Tree=octree::OcTreeDeviceView;
using Table=mesh3d::FacePatchView3D;
__device__ surface::BoxD box(Tree tree,int leaf) {
    return octree::cellBox(tree.grid,tree.codes[leaf],tree.levels[leaf]);
}

template<class T>
__device__ int lower(Slab<T> s,Vec<T> x,bool strict) {
    int a=0,b=s.layers+1;
    while(a<b) {
        int m=a+(b-a)/2;
        double d=value(clip::distance(s.normal,x,s.cut[m]));
        if(d>0 || (strict && d==0))a=m+1;
        else b=m;
    }
    return a;
}

template<class T>
__global__ void validate(Slab<T> s,octree::GridGeometry grid,int* err,bool joinOuterLayers) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<=s.layers) {
        auto x=s.cut[i];
        Vec<T> span{};
        for(int k=0;k<3;k++)span[k]=fmax(fabs(grid.origin[k]),fabs(grid.upper[k]));
        if(!isfinite(value(x)) || !isfinite(tangent(x)) ||
           (i && !(value(x)-value(s.cut[i-1])>
                clip::uncertainty(s.normal,span,x)+clip::uncertainty(s.normal,span,s.cut[i-1]))))
            atomicOr(err,1);
    }
    if(i==0) {
        auto l=dot(s.normal,s.normal);
        if(!(fabs(value(l)-1.)<1.e-12 && fabs(tangent(l))<1.e-12))atomicOr(err,2);
        for(int a=0;a<3;a++)if(grid.isPeriodic(a) &&
            (value(s.normal[a])!=0. || tangent(s.normal[a])!=0.)) {
            // A finite plate can join the exterior layers through one
            // periodic seam. No layer boundary may cut across this seam.
            double n=value(s.normal[a]);
            double lo=n>0.?grid.origin[a]:-grid.upper[a],hi=n>0.?grid.upper[a]:-grid.origin[a];
            if(!joinOuterLayers || s.layers<3 || fabs(n)!=1. ||
               !(value(s.cut[0])<lo && value(s.cut[1])>lo &&
                 value(s.cut[s.layers-1])<hi && value(s.cut[s.layers])>hi))atomicOr(err,4);
            for(int d=0;d<3;d++)if(tangent(s.normal[d])!=0. || (d!=a && value(s.normal[d])!=0.))
                atomicOr(err,4);
        }
    }
}

// Prefix order: leaf pieces, clipped background faces, internal sections.
// A face exactly on plane j is encoded as first = -1-j. It joins the
// layers on opposite sides, or has one physical wall incidence.
template<class T>
__global__ void plan(Tree tree,Table table,Slab<T> s,int* first,int* size,int* event) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int n=tree.count,p=table.count;
    if(i>=n+p)return;
    auto b=i<n ? box(tree,i):table.patches[i-n].box(tree);
    Vec<T> x,y;
    clip::extremes(b,s.normal,x,y);
    int a=lower(s,x,true),end=lower(s,y,false);
    if(i<n) {
        first[n+p+i]=a;
        size[n+p+i]=max(0,end-a);
        for(int j=0;j<8;j++) {
            auto v=clip::corner<T>(b,j);
            int k=lower(s,v,false);
            if(k<=s.layers && value(clip::distance(s.normal,v,s.cut[k]))==0.)atomicExch(event,1);
        }
    } else if(end<a) {
        auto& f=table.patches[i-n];
        int k=end-(f.normalSign()*value(s.normal[f.axis()])>0.);
        first[i]=-1-end;
        size[i]=int(f.neighbor!=mesh3d::missing || (k>=0 && k<s.layers));
        return;
    }
    first[i]=max(0,a-1);
    size[i]=max(0,min(s.layers,end)-first[i]);
}

struct Runs {
    const int *first,*start;
    __device__ int index(int id,int layer) const {
        int pos=start[id]+layer-first[id];
        return pos>=start[id] && pos<start[id+1] ? pos:-1;
    }
};

__device__ Boundary kind(int cut,int layers) {
    return cut==0 ? Boundary::Lower : cut==layers ? Boundary::Upper : Boundary::Interior;
}

template<class T>
__global__ void facets(Tree tree,Table table,Slab<T> s,Runs r,Facet<T>* faces,int* err) {
    int j=blockIdx.x*blockDim.x+threadIdx.x,n=tree.count,p=table.count;
    if(j>=p+n)return;
    int id=n+j;
    for(int row=r.start[id];row<r.start[id+1];row++) {
        int layer=r.first[id]+row-r.start[id];
        auto& f=faces[row-r.start[n]];
        if(j>=p) {
            int leaf=j-p;
            f.left=r.index(leaf,layer-1);
            f.right=r.index(leaf,layer);
            f.normal=s.normal;
            f.boundary=kind(layer,s.layers);
            clip::section(f.polygon,box(tree,leaf),s.normal,s.cut[layer],err);
        } else {
            auto& patch=table.patches[j];
            int axis=patch.axis(),sign=patch.normalSign();
            f.normal={}; f.normal[axis]=T(sign);
            f.shift[axis]=patch.shift(tree.grid);
            clip::rectangle(f.polygon,patch.box(tree),axis,sign);
            bool domain=patch.neighbor==mesh3d::missing;
            f.boundary=domain ? Boundary::Box : Boundary::Interior;
            int l=layer,h=layer;
            if(f.shift[axis] && value(s.normal[axis])!=0.)h=l?0:s.layers-1;
            if(layer<0) {
                int k=-1-layer;
                l=k-(sign*value(s.normal[axis])>0.);
                h=2*k-1-l;
                if(k==0 || k==s.layers)f.boundary=kind(k,s.layers);
            } else {
                Polygon<T> tmp;
                clip::half(f.polygon,tmp,s.normal,s.cut[layer],1,err);
                clip::half(tmp,f.polygon,s.normal,s.cut[layer+1],-1,err);
            }
            f.left=r.index(patch.owner,l);
            f.right=domain ? -1:r.index(patch.neighbor,h);
        }
        int adjacent=(f.left>=0)+(f.right>=0);
        if(adjacent!=(f.boundary==Boundary::Interior ? 2:1))atomicOr(err,32);
        f.area=clip::measure(f.polygon,f.normal,f.centre,err);
    }
}

template<class T>
__global__ void pieces(Tree tree,Table table,Slab<T> s,Runs r,const Facet<T>* faces,
                       Piece<T>* cells,int* err) {
    int leaf=blockIdx.x*blockDim.x+threadIdx.x,n=tree.count;
    if(leaf>=n || r.start[leaf]==r.start[leaf+1])return;
    Vec<T> lo,hi;
    clip::extremes(box(tree,leaf),s.normal,lo,hi);
    T low=dot(lo,s.normal),high=dot(hi,s.normal);
    int cap=n+table.count+leaf;
    for(int c=r.start[leaf];c<r.start[leaf+1];c++) {
        auto& a=cells[c];
        int k=r.first[leaf]+c-r.start[leaf];
        a.leaf=leaf;a.layer=k;a.count=0;a.volume=0.;a.centre={};
        a.fullLeaf=value(clip::distance(s.normal,lo,s.cut[k]))>=0. &&
                   value(clip::distance(s.normal,hi,s.cut[k+1]))<=0.;
        T d0=value(low)>value(s.cut[k]) ? low:s.cut[k];
        T d1=value(high)<value(s.cut[k+1]) ? high:s.cut[k+1];
        // The segment connecting opposite box corners brackets this piece.
        auto origin=lo+(hi-lo)*(((d0-low)+(d1-low))*(.5/(high-low)));
        for(int dir=0;dir<6;dir++) {
            auto fan=table.face(leaf,dir);
            for(unsigned part=0;part<fan.count;part++) {
                int face=fan.first+part,id=n+face;
                if(r.start[id]==r.start[id+1])continue;
                bool right=table.patches[face].direction!=dir;
                bool seam=table.patches[face].shift(tree.grid)!=0. && value(s.normal[dir/2])!=0.;
                int row=r.first[id]<0 || seam ? r.start[id]:r.index(id,k);
                if(row<0)continue;
                int f=row-r.start[n];
                if((r.first[id]<0 || seam) && (right?faces[f].right:faces[f].left)!=c)continue;
                clip::attach(a,c,f,right,faces,origin,err);
            }
        }
        for(int b=0;b<2;b++) {
            int row=r.index(cap,k+b);
            if(row>=0)clip::attach(a,c,row-r.start[n],!b,faces,origin,err);
        }
        if(!(value(a.volume)>0.) || !isfinite(value(a.volume)) || !isfinite(tangent(a.volume)) ||
           a.count<4) {atomicOr(err,128);continue;}
        a.centre=origin+a.centre*(1./a.volume);
    }
}
}

template<class T>
Mesh<T> SlabMesh<T>::build(Tree tree,Table table,Slab<T> slab,bool joinOuterLayers) {
    if(!tree.count || !table.patches || !table.first || tree.count!=table.leaves ||
       !slab.cut || slab.layers<1 || slab.layers>INT_MAX/2 ||
       (2LL*tree.count+table.count)*(slab.layers+1LL)>INT_MAX-256)
        throw std::invalid_argument("invalid slab or excessive index range");
    int n=tree.count,p=table.count,items=2*n+p;
    status_.resizeDiscard(2);status_.fillBytes(0);
    validate<<<blocks(slab.layers+1),threads>>>(slab,tree.grid,status_.data(),joinOuterLayers);
    if(status_.download()[0])throw std::invalid_argument("invalid slab normal, periodicity or layer order");
    first_.resizeDiscard(items);
    size_.resizeDiscard(items+1);
    start_.resizeDiscard(items+1);
    plan<<<blocks(n+p),threads>>>(tree,table,slab,first_.data(),size_.data(),status_.data()+1);
    gpu::check(cudaMemsetAsync(size_.data()+items,0,sizeof(int)),"end slab counts");
    size_t bytes=0;
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,size_.data(),start_.data(),items+1),"plan slab scan");
    scratch_.resizeDiscard(bytes);
    gpu::check(cub::DeviceScan::ExclusiveSum(scratch_.data(),bytes,size_.data(),start_.data(),items+1),"scan slab");
    int count=0,total=0;
    gpu::check(cudaMemcpy(&count,start_.data()+n,sizeof(int),cudaMemcpyDeviceToHost),"count fluid pieces");
    gpu::check(cudaMemcpy(&total,start_.data()+items,sizeof(int),cudaMemcpyDeviceToHost),"count facets");
    cells_.resizeDiscard(count);faces_.resizeDiscard(total-count);
    // Unused fan/vertex slots and structure padding must also be defined
    // when complete records cross a device boundary or are downloaded.
    cells_.fillBytes(0);
    faces_.fillBytes(0);
    Runs r{first_.data(),start_.data()};
    facets<<<blocks(p+n),threads>>>(tree,table,slab,r,faces_.data(),status_.data());
    pieces<<<blocks(n),threads>>>(tree,table,slab,r,faces_.data(),cells_.data(),status_.data());
    gpu::check(cudaGetLastError(),"clip wall layers");
    auto status=status_.download();
    if(status[0])throw std::runtime_error("invalid clipped geometry, flags="+std::to_string(status[0]));
    return {cells_.data(),faces_.data(),count,total-count,status[1]!=0,start_.data()};
}

template class SlabMesh<double>;
template class SlabMesh<Dual>;
} // namespace arborflow::three::sharp
