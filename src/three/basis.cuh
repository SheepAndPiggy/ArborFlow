#pragma once
#include <arborflow/three/types.cuh>
#include <DeviceArray.hpp>

namespace arborflow::three {
constexpr int threads=128;
inline int blocks(int n) { return (n+threads-1)/threads; }
constexpr double pi=3.14159265358979323846;
constexpr int nodes=27;
constexpr double minimumMobility=1e-4;

__host__ __device__ constexpr int stride(int axis) { return axis==0 ? 1 : axis==1 ? 3 : 9; }
__host__ __device__ constexpr int coordinate(int k, int axis) { return k/stride(axis)%3; }
__host__ __device__ constexpr int tangential(int axis, int d) { return d+(d>=axis); }
__host__ __device__ constexpr int node(int axis, int l, int i, int j) {
    return l*stride(axis)+i*stride(tangential(axis,0))+j*stride(tangential(axis,1));
}
__host__ __device__ constexpr double weight(int i) { return i==1 ? 2./3 : 1./6; }
__host__ __device__ constexpr double mass(int k) {
    return weight(k%3)*weight(k/3%3)*weight(k/9);
}
__host__ __device__ constexpr double basis(int i, double s) {
    return i==0 ? (1-s)*(1-2*s) : i==1 ? 4*s*(1-s) : s*(2*s-1);
}
__host__ __device__ constexpr double deriv(int i, int j) {
    // Q2 basis derivatives on [0,1], avoid a dynamically indexed local table.
    return j==1 ? 4*(1-i) : 2*i+j-3;
}
// Prolong the large trace to a child GLL node. The return map is the
// quadrature-mass adjoint including the one-dimensional Jacobian ratio.
__host__ __device__ constexpr double prolong(int half, int child, int parent) {
    return basis(parent,0.5*half+0.25*child);
}
__host__ __device__ constexpr double restrictFace(int half, int parent, int child) {
    return 0.5*weight(child)*prolong(half,child,parent)/weight(parent);
}
} // namespace arborflow::three
