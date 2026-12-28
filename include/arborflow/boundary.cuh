#pragma once
#include "types.cuh"

namespace arborflow {
// A host launcher submits a geometry kernel on the default CUDA stream.
// The step pointer, cell array and 9*count output nodes are all on device.
using BoundaryLauncher=void (*)(const Cell* cells, int count, Motion motion,
                                double epsilonCells, const int* step, double dt,
                                Boundary* output);

// Supply the normal pointing into the fluid and a solenoidal wall extension.
// d>0 in fluid. Preserve a ghost layer behind the wall for the DG stencil.
// The BDIM moments themselves retain their original compact support.
__device__ inline Boundary moments(Boundary b, Dual d, double eps, Dual depth=0) {
    constexpr double pi=3.14159265358979323846;
    b.mu0=0;
    b.mu1=0;
    if(depth.v==0) depth=2*eps;
    b.extension=0;
    if(d.v<=-depth.v) { b.distance=-depth; return b; }
    if(d.v<0) {
        Dual q=(depth+d)/eps;
        b.extension=q.v>=1 ? Dual(1) : q*q*(3-2*q);
    }
    if(d.v<=-eps) { b.distance=d; return b; }
    if(d.v>=eps) { b.distance=eps; b.mu0=1; return b; }
    b.distance=d;
    Dual q=d/eps, sn=sine(pi*q), cs=cosine(pi*q);
    b.mu0=0.5*(1+q+sn/pi);
    b.mu1=eps*(0.25*(1-q*q)-(q*sn+(1+cs)/pi)/(2*pi));
    return b;
}
} // namespace arborflow
