#pragma once
#include "modal.cuh"

namespace arborflow::three::sharp {

// Weighted normal derivative trace bounds for constant-coefficient
// Laplace diffusion. The wall chart starts at the wall, so its last
// coordinate spans one layer depth rather than two half widths.
template<class T>
__device__ T faceMetric(const Mass<T>& a,Vec<T> n) {
    auto v=a.chart.grad.project(n);
    if(a.wall)v.z=v.z*2.;
    return root(dot(v,v));
}

template<class T> struct TraceBound {
    T transverse,axial;
    __device__ T scale(const Mass<T>& a,Vec<T> n,int axis) const {
        return value(n[axis])!=0. ? axial:transverse*faceMetric(a,n);
    }
};

// On fluid interfaces each incidence has weight 1/2. On prescribed
// box boundaries the weight is 1 and the corresponding scale doubles.
// Physical immersed walls and the natural exit have no jump penalty.
template<class T>
void traceBounds(Space<T> s,TraceBound<T>* bounds);

} // namespace arborflow::three::sharp
