#pragma once
#include "basis.cuh"
#include <type_traits>

namespace arborflow::three {
// One warp owns all Q2 nodes of an element. Call exchanges in uniform
// control flow across the 27 live lanes, including face/interior lanes.
constexpr unsigned nodeMask=(1u<<nodes)-1;
constexpr int warpCells=threads/32;
__device__ inline int cellLane() { return threadIdx.x%32; }
__device__ inline int warpCell() { return blockIdx.x*warpCells+threadIdx.x/32; }
inline int cellBlocks(int n) { return (n+warpCells-1)/warpCells; }
template<class T>
__device__ inline T exchange(T x,int lane) {
    if constexpr(std::is_same_v<T,double>) return __shfl_sync(nodeMask,x,lane);
    else return {__shfl_sync(nodeMask,x.v,lane),__shfl_sync(nodeMask,x.d,lane)};
}
} // namespace arborflow::three
