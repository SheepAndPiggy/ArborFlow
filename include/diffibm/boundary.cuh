#pragma once
#include "types.cuh"

namespace diffibm {
// A host launcher submits a geometry kernel on the default CUDA stream.
// The step pointer, cell array and 9*count output nodes are all on device.
using BoundaryLauncher=void (*)(const Cell* cells, int count, Motion motion,
                                double epsilonCells, const int* step, double dt,
                                Boundary* output);

// Supply the normal pointing into the fluid and a solenoidal wall extension.
// Signed distance is positive in the fluid and truncated outside the band.
__device__ inline Boundary moments(Boundary b, Dual d, double eps) {
    constexpr double pi=3.14159265358979323846;
    b.mu0=0;
    b.mu1=0;
    if(d.v<=-eps) { b.distance=-eps; return b; }
    if(d.v>=eps) { b.distance=eps; b.mu0=1; return b; }
    b.distance=d;
    Dual q=d/eps, sn=sine(pi*q), cs=cosine(pi*q);
    b.mu0=0.5*(1+q+sn/pi);
    b.mu1=eps*(0.25*(1-q*q)-(q*sn+(1+cs)/pi)/(2*pi));
    return b;
}
} // namespace diffibm
