#include "plate.cuh"
#include "clip.cuh"
#include <cub/device/device_scan.cuh>
#include <climits>
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
using Tree=octree::OcTreeDeviceView;

template<class T>
__device__ bool near(int layer,Plate<T> p) {
    return layer==p.plane-1 || layer==p.plane;
}

// The strict and non-strict limits distinguish a genuine crossing
// from a face lying exactly on a tip plane. Use the same rounding
// tests in the counting, clipping and reconstruction kernels.
struct Range {
    int lo=2,hi=0;
    template<class T>
    __device__ void visit(const Polygon<T>& polygon,Plate<T> p,int* contact) {
        for(int i=0;i<polygon.count;i++) {
            auto x=polygon.point[i];
            double a=value(clip::distance(p.tangent,x,p.begin));
            double b=value(clip::distance(p.tangent,x,p.end));
            if(!a || !b)atomicExch(contact,1);
            lo=min(lo,int(a>=0.)+int(b>=0.));
            hi=max(hi,int(a>0.)+int(b>0.));
        }
    }
};

template<class T>
__device__ bool interface(const Mesh<T>& mesh,const Facet<T>& f,Plate<T> p) {
    return f.left>=0 && f.right>=0 &&
           min(mesh.cells[f.left].layer,mesh.cells[f.right].layer)==p.plane-1 &&
           max(mesh.cells[f.left].layer,mesh.cells[f.right].layer)==p.plane;
}

template<class T>
__global__ void validate(octree::GridGeometry g,Slab<T> s,Plate<T> p,int* status) {
    auto dotNT=dot(s.normal,p.tangent),len=dot(p.tangent,p.tangent);
    if(!(fabs(value(dotNT))<1.e-12 && fabs(tangent(dotNT))<1.e-12 &&
         fabs(value(len)-1.)<1.e-12 && fabs(tangent(len))<1.e-12))status[0]=1;
    surface::BoxD box{};
    for(int d=0;d<3;d++) {
        box.lo[d]=g.origin[d];box.hi[d]=g.upper[d];
        if(g.isPeriodic(d) && (value(p.tangent[d])!=0. || tangent(p.tangent[d])!=0.))status[0]=1;
    }
    Vec<T> lo,hi;
    clip::extremes(box,s.normal,lo,hi);
    if(!(value(clip::distance(s.normal,lo,s.cut[0]))>0. &&
         value(clip::distance(s.normal,hi,s.cut[s.layers]))<0.))status[0]=2;
    if(!(isfinite(value(p.begin)) && isfinite(value(p.end)) &&
         isfinite(tangent(p.begin)) && isfinite(tangent(p.end)) &&
         value(p.end)>value(p.begin)))status[0]=4;
}

// The first block of rows holds cells. The next two blocks hold
// clipped old facets and new internal tip sections, respectively.
template<class T>
__global__ void plan(Mesh<T> m,Plate<T> p,int* first,int* size,int* status) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=m.count;
    if(i>=n+m.faceCount)return;
    if(i<n) {
        const auto& a=m.cells[i];
        Range r;
        if(near(a.layer,p)) {
            for(int k=0;k<a.count;k++)
                r.visit(m.faces[abs(a.face[k])-1].polygon,p,status+1);
        } else r.lo=0;
        if(r.hi<r.lo){atomicOr(status,8);return;}
        first[i]=r.lo;
        size[i]=1+r.hi-r.lo;
        size[n+m.faceCount+i]=r.hi-r.lo;
        return;
    }
    const auto& f=m.faces[i-n];
    Range r;
    if((f.left>=0 && near(m.cells[f.left].layer,p)) ||
       (f.right>=0 && near(m.cells[f.right].layer,p)))r.visit(f.polygon,p,status+1);
    else r.lo=0;
    first[i]=r.lo>r.hi?-1-r.hi:r.lo;
    size[i]=max(1,r.hi-r.lo+1);
    if(interface(m,f,p)) {
        if(r.lo<=1 && r.hi>=1) {
            ++size[i]; // one wall trace for each fluid side
            atomicAdd(status+2,1);
        }
        if(r.lo==0 || r.hi==2)atomicAdd(status+3,1);
    }
}

struct Rows {
    const int *start,*first;
    template<class T>
    __device__ int cell(Mesh<T> m,Plate<T> p,int i,int strip,int* error) const {
        if(i<0)return -1;
        int c=start[i];
        if(near(m.cells[i].layer,p))c+=strip-first[i];
        if(c<start[i] || c>=start[i+1]){atomicOr(error,32);return -1;}
        return c;
    }
};

template<class T>
__device__ void restrictFace(Polygon<T>& result,const Polygon<T>& src,Plate<T> p,int strip,int* error) {
    if(!strip)clip::half(src,result,p.tangent,p.begin,-1,error);
    else if(strip==2)clip::half(src,result,p.tangent,p.end,1,error);
    else {
        Polygon<T> tmp;
        clip::half(src,tmp,p.tangent,p.begin,1,error);
        clip::half(tmp,result,p.tangent,p.end,-1,error);
    }
}

template<class T>
__global__ void facets(Tree tree,Mesh<T> m,Slab<T> s,Plate<T> p,Rows r,Facet<T>* out,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.faceCount+m.count)return;
    int id=m.count+i,offset=r.start[m.count],row=r.start[id]-offset,end=r.start[id+1]-offset;
    if(row==end)return;
    if(i>=m.faceCount) {
        int cell=i-m.faceCount;
        const auto& a=m.cells[cell];
        int j=r.first[cell];
        for(;row<end;row++,j++) {
            auto& f=out[row];
            f.left=r.start[cell]+j-r.first[cell];f.right=f.left+1;
            f.normal=p.tangent;f.boundary=Boundary::Interior;
            auto box=octree::cellBox(tree.grid,tree.codes[a.leaf],tree.levels[a.leaf]);
            Polygon<T> section,tmp;
            clip::section(section,box,f.normal,j?p.end:p.begin,error);
            clip::half(section,tmp,s.normal,s.cut[a.layer],1,error);
            clip::half(tmp,f.polygon,s.normal,s.cut[a.layer+1],-1,error);
            f.area=clip::measure(f.polygon,f.normal,f.centre,error);
        }
        return;
    }
    const auto& original=m.faces[i];
    int first=r.first[id],strip=first;
    bool single=end==row+1,wall=interface(m,original,p);
    while(row<end) {
        auto& f=out[row++];
        f=original;
        int l=strip,h=strip;
        if(first<0) {
            int k=-1-first;
            l=k+int(value(dot(f.normal,p.tangent))<0.);
            h=2*k+1-l;
        } else if(!single) {
            restrictFace(f.polygon,original.polygon,p,strip,error);
            f.area=clip::measure(f.polygon,f.normal,f.centre,error);
        }
        f.left=r.cell(m,p,original.left,l,error);
        f.right=r.cell(m,p,original.right,h,error);
        if(wall && strip==1) {
            if(row==end){atomicOr(error,64);return;}
            auto& other=out[row++];
            other=f;
            // Retain the common orientation. Incidence signs make the
            // two physical normals opposite. There is no pressure link.
            f.right=-1;other.left=-1;
            bool below=m.cells[original.left].layer<p.plane;
            f.boundary=below?Boundary::Upper:Boundary::Lower;
            other.boundary=below?Boundary::Lower:Boundary::Upper;
        }
        ++strip;
    }
}

template<class T>
__global__ void pieces(Mesh<T> m,Rows r,const Facet<T>* faces,Piece<T>* result,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.count)return;
    const auto& old=m.cells[i];
    int offset=r.start[m.count];
    for(int c=r.start[i];c<r.start[i+1];c++) {
        auto& a=result[c];
        a.leaf=old.leaf;a.layer=old.layer;
        a.strip=r.first[i]+c-r.start[i];
        a.fullLeaf=old.fullLeaf && r.start[i+1]==r.start[i]+1;
        Vec<T> origin{};
        for(int k=0;k<=old.count;k++) {
            int ref=k<old.count?old.face[k]:0;
            int id=m.count+(ref?abs(ref)-1:m.faceCount+i);
            for(int j=r.start[id]-offset;j<r.start[id+1]-offset;j++) {
                auto& f=faces[j];
                bool right=ref?ref<0:f.right==c;
                if((right?f.right:f.left)!=c)continue;
                if(!a.count)origin=f.vertex(0,right);
                clip::attach(a,c,j,right,faces,origin,error);
            }
        }
        if(!(value(a.volume)>0.) || !isfinite(value(a.volume)) || !isfinite(tangent(a.volume)) ||
           a.count<4) {atomicOr(error,128);continue;}
        a.centre=origin+a.centre*(1./a.volume);
    }
}

__global__ void indexLeaves(int count,const int* old,const int* start,int* current) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<=count)current[i]=start[old[i]];
}
} // namespace

template<class T>
Mesh<T> PlateMesh<T>::build(Tree tree,mesh3d::FacePatchView3D patches,Slab<T> layers,Plate<T> p) {
    if(p.plane<=0 || p.plane>=layers.layers || !layers.cut)
        throw std::invalid_argument("expected an internal plate plane");
    status_.resizeDiscard(4);status_.fillBytes(0);
    validate<<<1,1>>>(tree.grid,layers,p,status_.data());
    if(status_.download()[0])throw std::invalid_argument("invalid plate, layer envelope or periodicity");
    auto base=base_.build(tree,patches,layers);
    int n=base.count,h=base.faceCount;
    if(5ll*n+4ll*h>INT_MAX-256)throw std::overflow_error("plate subdivision too large");
    int rows=2*n+h;
    first_.resizeDiscard(n+h);size_.resizeDiscard(rows+1);start_.resizeDiscard(rows+1);
    size_.fillBytes(0);
    plan<<<blocks(n+h),threads>>>(base,p,first_.data(),size_.data(),status_.data());
    auto status=status_.download();
    if(status[0] || !status[2] || !status[3])throw std::invalid_argument("plate needs wall and open sections");
    std::size_t bytes=0;
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,size_.data(),start_.data(),rows+1),"plan plate scan");
    scratch_.resizeDiscard(bytes);
    gpu::check(cub::DeviceScan::ExclusiveSum(scratch_.data(),bytes,size_.data(),start_.data(),rows+1),"plate scan");
    int count,total;
    gpu::check(cudaMemcpy(&count,start_.data()+n,sizeof(int),cudaMemcpyDeviceToHost),"plate cells");
    gpu::check(cudaMemcpy(&total,start_.data()+rows,sizeof(int),cudaMemcpyDeviceToHost),"plate faces");
    cells_.resizeDiscard(count);faces_.resizeDiscard(total-count);leafStart_.resizeDiscard(tree.count+1);
    cells_.fillBytes(0);faces_.fillBytes(0);
    Rows r{start_.data(),first_.data()};
    facets<<<blocks(n+h),threads>>>(tree,base,layers,p,r,faces_.data(),status_.data());
    pieces<<<blocks(n),threads>>>(base,r,faces_.data(),cells_.data(),status_.data());
    indexLeaves<<<blocks(tree.count+1),threads>>>(tree.count,base.leafStart,start_.data(),leafStart_.data());
    gpu::check(cudaGetLastError(),"subdivide finite plate");
    auto error=status_.download()[0];
    if(error)throw std::runtime_error("invalid plate subdivision: "+std::to_string(error));
    Mesh<T> mesh{cells_.data(),faces_.data(),count,total-count,base.contact || status[1]!=0,leafStart_.data()};
    mesh.plate=p.plane;
    return mesh;
}

template class PlateMesh<double>;
template class PlateMesh<Dual>;
} // namespace arborflow::three::sharp
