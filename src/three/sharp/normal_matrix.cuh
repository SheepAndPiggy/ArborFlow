#pragma once
#include "coupling.cuh"

namespace arborflow::three::sharp {

// H = F^-1 F^-T for a spatially uniform, volume-preserving deformation.
// A reference velocity projection must use H in both the normal
// equation and the correction. The divergence itself stays unchanged.
template<class T>
__device__ Vec<T> applyMetric(const Symmetric<T>& h,Vec<T> v) {
    return h.column(0)*v.x+h.column(1)*v.y+h.column(2)*v.z;
}
template<class T>
__device__ Symmetric<double> primalMetric(const Symmetric<T>& h) {
    return {value(h.xx),value(h.yy),value(h.zz),value(h.xy),value(h.xz),value(h.yz)};
}

struct NormalBlocks {
    const int *offsets,*columns;
    const double* values;
    // Each stored block is column major, with rows sorted by column id.
    __device__ const double* find(int i,int j,int width) const {
        int lo=offsets[i],hi=offsets[i+1];
        while(lo<hi) {
            int k=lo+(hi-lo)/2;
            if(columns[k]<j)lo=k+1;
            else hi=k;
        }
        return lo<offsets[i+1] && columns[lo]==j ? values+std::size_t(lo)*width*width:nullptr;
    }
};

// Scratch does not contain geometry between calls. The two frames of a
// moving solve can share this storage; a static solve can release it.
struct MatrixWork {
    gpu::DeviceArray<std::byte> scan;
    gpu::DeviceArray<unsigned long long> first,key,sortedKey;
    gpu::DeviceArray<int2> path,sorted;
    gpu::DeviceArray<int> offsets,counts;
};

// Optional static-geometry cache of the primal normal matrix. The
// pressure RHS, correction and tangents still use the original pair.
class NormalMatrix {
public:
    template<class T> void build(Coupling<T> op,MatrixWork& scratch,bool keepPaths=false);
    template<class T> void updateMetric(Coupling<T> op,const Symmetric<T>* metric);
    void multiply(const double* p,double* out) const;
    NormalBlocks view() const {return {offsets_.data(),columns_.data(),entries_.data()};}
    std::size_t blockCount() const {return columns_.size();}
    std::size_t bytes() const {
        return sizeof(int)*(offsets_.size()+columns_.size()+pathStart_.size())+
               sizeof(int2)*(paths_.size()+pairs_.size())+sizeof(double)*entries_.size();
    }
private:
    int width_=np;
    gpu::DeviceArray<int> offsets_,columns_;
    gpu::DeviceArray<double> entries_;
    gpu::DeviceArray<int> pathStart_;
    gpu::DeviceArray<int2> paths_,pairs_;
};

} // namespace arborflow::three::sharp
