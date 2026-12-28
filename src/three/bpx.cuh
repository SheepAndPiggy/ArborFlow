#pragma once
#include "mixed.cuh"

namespace arborflow::three {
// Continuous trilinear auxiliary spaces on the nested octree. A vertex is
// present at a given depth only when all eight incident octants exist there.
struct Patch {
    int child[8], incident[8], vertex[8];
    int parent, octant, first, depth;
};
constexpr int depths=22;
struct Ranges {
    int begin[depths], end[depths], count, levels;
};
// Only the BPX auxiliary vectors and their interlevel arithmetic may
// use FP32. DG pressure, residuals, block inverses and dot products stay
// in FP64, including the tangent solve and stopping criterion.
#ifdef ARBORFLOW_FP32_BPX
using BpxReal=float;
#else
using BpxReal=double;
#endif
struct BpxVector { BpxReal v[8]; };
struct Multilevel {
    const Patch* nodes;
    const Ranges* levels;
    const double* scale;
    BpxVector* restricted;
    BpxVector* prolonged;
    BpxReal* correction;
};
class Hierarchy {
public:
    void build(Grid grid);
    void weights(Grid grid,const double* w);
    Multilevel view() {
        return {nodes_.data(),levels_.data(),scale_.data(),restricted_.data(),
                prolonged_.data(),correction_.data()};
    }
private:
    int span_=0;
    gpu::DeviceArray<Patch> nodes_;
    gpu::DeviceArray<Ranges> levels_{1};
    gpu::DeviceArray<int> slots_,counts_{depths};
    gpu::DeviceArray<double> scale_,averages_;
    gpu::DeviceArray<BpxReal> correction_;
    gpu::DeviceArray<BpxVector> restricted_,prolonged_;
};

// Eight pressure modes or vertices occupy the low three lane bits.
// The modal-to-vertex map is H D with a tensor-product Hadamard H.
// Its transpose D H uses exactly the same three exchanges.
__device__ inline double vertexScale(int i) {
    double x=.125;
    for(int b=1;b<=4;b*=2) if(i&b) x*=-1/rt3;
    return x;
}
__device__ inline double hadamard(double x,int i,unsigned mask) {
    for(int b=1;b<=4;b*=2) {
        double y=__shfl_xor_sync(mask,x,b,8);
        x=(i&b) ? y-x : x+y;
    }
    return x;
}

__device__ inline BpxReal extend(const Multilevel& m,int c,int corner,unsigned mask) {
    const auto& patch=m.nodes[c];
    int id=patch.vertex[corner];
    BpxReal z=id>=0 ? m.correction[id] : 0;
    if(patch.parent>=0) {
        BpxReal x=m.prolonged[patch.parent].v[corner];
        for(int b=1;b<=4;b*=2) {
            BpxReal y=__shfl_xor_sync(mask,x,b,8);
            if((patch.octant^corner)&b) x=BpxReal(.5)*(x+y);
        }
        z+=x;
    }
    return z;
}

// In one dimension, P^T keeps the outside endpoint and adds half
// of each child's midpoint trace. Do this along x, then y, then z.
__device__ inline BpxReal mergePair(BpxReal lo,BpxReal hi,int i,int b,unsigned mask) {
    BpxReal inner=(i&b) ? lo : hi;
    BpxReal other=__shfl_xor_sync(mask,inner,b,8);
    return ((i&b) ? hi : lo)+BpxReal(.5)*(inner+other);
}
__device__ inline BpxReal restrictChildren(const Multilevel& m,int c,int i,unsigned mask) {
    BpxReal x[8];
    for(int q=0;q<8;q++) x[q]=m.restricted[m.nodes[c].child[q]].v[i];
    for(int q=0;q<4;q++) x[q]=mergePair(x[2*q],x[2*q+1],i,1,mask);
    for(int q=0;q<2;q++) x[q]=mergePair(x[2*q],x[2*q+1],i,2,mask);
    return mergePair(x[0],x[1],i,4,mask);
}
} // namespace arborflow::three
