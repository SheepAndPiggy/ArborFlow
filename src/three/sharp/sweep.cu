#include "sweep.cuh"
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
// Integrate the area trace with respect to the physical intercept, not
// time. At each corner height the section can change topology. Between
// two heights its area is quadratic and the first moment is cubic.
template<class T>
__device__ void integrate(const surface::BoxD& box,Vec<T> normal,const T* corner,
                          T a,T b,double sign,common::Measure<T>& out,int* error) {
    if(value(a)==value(b)) {
        if(tangent(a)!=tangent(b) && value(a)>value(corner[0]) && value(a)<value(corner[7])) {
            Polygon<T> section;
            Vec<T> centre{};
            clip::section(section,box,normal,a,error);
            T w=clip::measure(section,normal,centre,error)*((b-a)*sign);
            out.volume=out.volume+w;
            out.first=out.first+centre*w;
        }
        return;
    }
    if(value(a)>value(b)) {
        T tmp=a;a=b;b=tmp;
        sign=-sign;
    }
    for(int i=0;i<7;i++) {
        T lo=value(a)>value(corner[i]) ? a:corner[i];
        T hi=value(b)<value(corner[i+1]) ? b:corner[i+1];
        if(!(value(hi)>value(lo)))continue;
        T mid=lo+.5*(hi-lo),radius=.5*(hi-lo);
        for(int j=0;j<2;j++) {
            T cut=mid+radius*(j?.5773502691896258:-.5773502691896258);
            if(!(value(cut)>value(corner[i]) && value(cut)<value(corner[i+1])))continue;
            Polygon<T> section;
            clip::section(section,box,normal,cut,error);
            Vec<T> centre{};
            T weight=clip::measure(section,normal,centre,error)*(radius*sign);
            out.volume=out.volume+weight;
            out.first=out.first+centre*weight;
        }
    }
}
template<class T>
__global__ void swept(octree::OcTreeDeviceView tree,Slab<T> before,Slab<T> after,
                      common::Measure<T>* volume,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(unsigned(i)>=tree.count)return;
    auto b=octree::cellBox(tree.grid,tree.codes[i],tree.levels[i]);
    auto n=before.normal;
    T z[8];
    for(int k=0;k<8;k++) {
        T x=dot(n,clip::corner<T>(b,k));
        int j=k;
        while(j && value(x)<value(z[j-1])) {
            z[j]=z[j-1];--j;
        }
        z[j]=x;
    }
    common::Measure<T> a{};
    integrate(b,n,z,before.cut[0],after.cut[0],-1.,a,error);
    integrate(b,n,z,before.cut[before.layers],after.cut[after.layers],1.,a,error);
    volume[i]=a;
}
}

template<class T>
const common::Measure<T>* Sweep<T>::build(Region<T> a,Region<T> b) {
    if(!a.tree.count || a.tree.count!=b.tree.count || a.tree.codes!=b.tree.codes ||
       a.tree.levels!=b.tree.levels || !(a.tree.grid==b.tree.grid) || !a.slab.cut || !b.slab.cut)
        throw std::invalid_argument("sweep requires the same tree");
    for(int d=0;d<3;d++) {
        Dual n=a.slab.normal[d],m=b.slab.normal[d];
        if(n.v!=m.v || n.d!=m.d)throw std::invalid_argument("nonparallel sweep");
    }
    volume_.resizeDiscard(a.tree.count);
    status_.resizeDiscard(1);status_.fillBytes(0);
    swept<<<blocks(a.tree.count),threads>>>(a.tree,a.slab,b.slab,volume_.data(),status_.data());
    gpu::check(cudaGetLastError(),"swept volume");
    if(status_.download()[0])throw std::runtime_error("invalid wall sweep");
    return volume_.data();
}

template class Sweep<double>;
template class Sweep<Dual>;
} // namespace arborflow::three::sharp
