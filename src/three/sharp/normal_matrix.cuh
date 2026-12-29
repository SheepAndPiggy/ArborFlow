#pragma once
#include "coupling.cuh"

namespace arborflow::three::sharp {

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
    template<class T> void build(Coupling<T> op,MatrixWork& scratch);
    void multiply(const double* p,double* out) const;
    NormalBlocks view() const {return {offsets_.data(),columns_.data(),entries_.data()};}
    std::size_t blockCount() const {return columns_.size();}
    std::size_t bytes() const {
        return sizeof(int)*(offsets_.size()+columns_.size())+sizeof(double)*entries_.size();
    }
private:
    int width_=np;
    gpu::DeviceArray<int> offsets_,columns_;
    gpu::DeviceArray<double> entries_;
};

} // namespace arborflow::three::sharp
