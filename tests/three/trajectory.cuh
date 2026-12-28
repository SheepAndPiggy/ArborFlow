#pragma once
#include <arborflow/three/types.cuh>

namespace arborflow::three {
// Record the first differing frame without synchronizing every comparison.
__global__ void compareTopology(Grid a,Grid b,int step,int* failed) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(a.count!=b.count || (c<a.count && (a.codes[c]!=b.codes[c] || a.levels[c]!=b.levels[c])))
        atomicCAS(failed,0,step+1);
}
} // namespace arborflow::three
