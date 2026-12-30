#include "groups.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
template<class T>
__global__ void seeds(octree::OcTreeDeviceView tree,Vec<T> normal,const T* cut,Mesh<T> m,double threshold,
                      int* label,int* root,int* counts,int* parent) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.count)return;
    auto& a=m.cells[i];
    auto b=octree::cellBox(tree.grid,tree.codes[a.leaf],tree.levels[a.leaf]);
    if(m.axis>=0) {
        auto radial=a.centre-m.centreAtCut();
        radial[m.axis]=0.;
        double norm=sqrt(value(dot(radial,radial)));
        if(norm>0.)normal=radial*(1./norm);
    }
    double size=1.,projection=0.;
    for(int j=0;j<3;j++) {
        double h=b.hi[j]-b.lo[j];
        size*=h;
        projection+=fabs(value(normal[j]))/h;
    }
    double width=value(cut[a.layer+1])-value(cut[a.layer]);
    double support=size*fmin(1.,width*projection);
    bool good=value(a.volume)>=threshold*support;
    label[i]=good?i:-1;
    root[i]=good;
    if(m.axis>=0)parent[i]=i;
    if(!good)atomicAdd(counts,1);
}

// Synchronous graph distances, deterministic tie break. Only already
// rooted neighbours qualify, so a pair of small cells cannot form a cycle.
template<class T>
__global__ void extend(Mesh<T> m,const int* old,int* next,int* unresolved) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.count)return;
    int best=old[i];
    if(best<0) {
        double score=0.;
        auto& a=m.cells[i];
        for(int k=0;k<a.count;k++) {
            int id=a.face[k];
            auto& f=m.faces[abs(id)-1];
            int j=id>0?f.right:f.left;
            if(j<0 || old[j]<0 || a.layer!=m.cells[j].layer || a.strip!=m.cells[j].strip ||
               f.shift.x || f.shift.y || f.shift.z)continue;
            double area=value(f.area);
            if(area>score || (area==score && old[j]<best)) {
                best=old[j];score=area;
            }
        }
        if(best<0)atomicAdd(unresolved,1);
    }
    next[i]=best;
}

// On a coarse/fine transverse face a tiny cylindrical fragment can
// reach outside its selected root in both the axial and tangential
// directions. Use the full set of direct fine roots on that same
// subface fan. No fluid or velocity is transferred across a wall.
__device__ int representative(int* parent,int i) {
    for(;;) {
        int j=atomicAdd(parent+i,0);
        if(i==j)return i;
        i=j;
    }
}

__device__ void unite(int* parent,int i,int j) {
    // Strictly decreasing links prevent cycles. Simultaneous fans
    // touching the same seed converge to the minimum seed id.
    for(;;) {
        int a=representative(parent,i),b=representative(parent,j);
        if(a==b)return;
        int hi=max(a,b);
        if(atomicCAS(parent+hi,hi,min(a,b))==hi)return;
    }
}

template<class T>
__global__ void supportFace(Mesh<T> m,const octree::Level* levels,const int* label,int* parent) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.count)return;
    int j=label[i];
    auto& cell=m.cells[i];
    auto level=levels[m.cells[j].leaf];
    if(level!=levels[cell.leaf]+1)return;
    int axis=-1,sign=0;
    for(int k=0;k<cell.count;k++) {
        int id=cell.face[k];
        auto& f=m.faces[abs(id)-1];
        if((id>0?f.right:f.left)!=j)continue;
        for(int d=0;d<3;d++)if(d!=m.axis && fabs(value(f.normal[d]))>.5 && !f.shift[d]) {
            axis=d;
            sign=value(f.normal[d])*(id>0?1.:-1.)>0.?1:-1;
        }
    }
    if(axis<0)return; // no direct transverse attachment
    for(int k=0;k<cell.count;k++) {
        int id=cell.face[k];
        auto& f=m.faces[abs(id)-1];
        int h=id>0?f.right:f.left;
        if(h<0 || h==j || label[h]!=h || m.cells[h].layer!=cell.layer ||
           levels[m.cells[h].leaf]!=level || f.shift[axis] ||
           value(f.normal[axis])*(id>0?1.:-1.)*sign<.5)continue;
        unite(parent,j,h);
    }
}

__global__ void relabel(int n,const int* parent,int* label,int* root) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int j=label[i];
    while(j!=parent[j])j=parent[j];
    label[i]=j;
    root[i]=j==i;
}

__global__ void assign(int n,const int* label,const int* prefix,int* group,int* id) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {group[i]=prefix[label[i]];id[i]=i;}
}

template<class T>
__global__ void ranges(int n,const int* sorted,const int* member,const int* label,Group<T>* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && (i==0 || sorted[i]!=sorted[i-1])) {
        auto& g=out[sorted[i]];
        g.first=i;
        g.root=label[member[i]];
    }
}

template<class T>
__global__ void gather(Partition<T> m,Group<T>* out,int* error) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=m.count)return;
    auto& a=out[c];
    a.count=(c+1<m.count?out[c+1].first:m.mesh.count)-a.first;
    auto origin=m.mesh.cells[a.root].centre;
    Vec<T> moment{};
    T volume=0.;
    int wall=0;
    for(int j=0;j<a.count;j++) {
        auto& b=m.mesh.cells[m.member[a.first+j]];
        volume=volume+b.volume;
        moment=moment+(b.centre-origin)*b.volume;
        for(int k=0;k<b.count;k++) {
            auto type=m.mesh.faces[abs(b.face[k])-1].boundary;
            if(type==Boundary::Lower)wall|=1;
            if(type==Boundary::Upper)wall|=2;
        }
    }
    if(wall==3)atomicExch(error,1);
    a.wall=(wall==1?-1:wall==2?1:0);
    a.volume=volume;a.centre=origin+moment*(1./volume);
}
}

template<class T>
Partition<T> Aggregates<T>::build(octree::OcTreeDeviceView tree,Slab<T> slab,Mesh<T> mesh,
                                  double threshold,int maxRings) {
    if(mesh.axis>=0 || slab.layers<1)throw std::invalid_argument("expected plane layers");
    return aggregate(tree,slab.normal,slab.cut,mesh,threshold,maxRings);
}
template<class T>
Partition<T> Aggregates<T>::build(octree::OcTreeDeviceView tree,Rings<T> rings,Mesh<T> mesh,
                                  double threshold,int maxRings) {
    if(mesh.axis!=rings.axis || rings.axis<0 || rings.layers<2)throw std::invalid_argument("expected rings");
    return aggregate(tree,{},rings.radius,mesh,threshold,maxRings);
}
template<class T>
Partition<T> Aggregates<T>::aggregate(octree::OcTreeDeviceView tree,Vec<T> normal,const T* cut,
                                      Mesh<T> mesh,double threshold,int maxRings) {
    if(!(threshold>=0. && threshold<=1.) || maxRings<0 || !mesh.count ||
       !cut || !tree.count)throw std::invalid_argument("invalid aggregate request");
    int n=mesh.count;
    group_.resizeDiscard(n);member_.resizeDiscard(n);
    label_.resizeDiscard(n);next_.resizeDiscard(n);
    root_.resizeDiscard(n+1);prefix_.resizeDiscard(n+1);
    sorted_.resizeDiscard(n);id_.resizeDiscard(n);
    counts_.resizeDiscard(1);counts_.fillBytes(0);
    seeds<<<blocks(n),threads>>>(tree,normal,cut,mesh,threshold,label_.data(),root_.data(),counts_.data(),
                                 id_.data());
    gpu::check(cudaMemsetAsync(root_.data()+n,0,sizeof(int)),"root sentinel");
    int missing=counts_.download()[0],rounds=0;
    while(missing && rounds<maxRings) {
        counts_.fillBytes(0);
        extend<<<blocks(n),threads>>>(mesh,label_.data(),next_.data(),counts_.data());
        int remain=counts_.download()[0];
        if(remain==missing)break;
        missing=remain;
        label_.swap(next_);
        ++rounds;
    }
    if(missing)throw std::runtime_error("no same-layer support for "+std::to_string(missing)+" pieces");

    if(mesh.axis>=0 && rounds) {
        supportFace<<<blocks(n),threads>>>(mesh,tree.levels,label_.data(),id_.data());
        relabel<<<blocks(n),threads>>>(n,id_.data(),label_.data(),root_.data());
    }

    size_t a=0,b=0;
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,a,root_.data(),prefix_.data(),n+1),"plan root scan");
    gpu::check(cub::DeviceRadixSort::SortPairs(nullptr,b,group_.data(),sorted_.data(),id_.data(),
                                              member_.data(),n),"plan member sort");
    scratch_.resizeDiscard(std::max(a,b));
    gpu::check(cub::DeviceScan::ExclusiveSum(scratch_.data(),a,root_.data(),prefix_.data(),n+1),"root scan");
    int count;
    gpu::check(cudaMemcpy(&count,prefix_.data()+n,sizeof(int),cudaMemcpyDeviceToHost),"count groups");
    groups_.resizeDiscard(count);groups_.fillBytes(0);
    assign<<<blocks(n),threads>>>(n,label_.data(),prefix_.data(),group_.data(),id_.data());
    gpu::check(cub::DeviceRadixSort::SortPairs(scratch_.data(),b,group_.data(),sorted_.data(),id_.data(),
                                              member_.data(),n),"sort members");
    ranges<<<blocks(n),threads>>>(n,sorted_.data(),member_.data(),label_.data(),groups_.data());
    Partition<T> view{mesh,group_.data(),member_.data(),groups_.data(),count,rounds};
    gather<<<blocks(count),threads>>>(view,groups_.data(),counts_.data());
    gpu::check(cudaGetLastError(),"aggregate groups");
    if(counts_.download()[0])throw std::runtime_error("both walls in one element: add a normal layer");
    return view;
}
template class Aggregates<double>;
template class Aggregates<Dual>;
} // namespace arborflow::three::sharp
