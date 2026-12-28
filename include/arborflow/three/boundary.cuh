#pragma once
#include "types.cuh"
#include <type_traits>

namespace arborflow::three {
template<class T> struct Boundary {
    // Unit normal into the fluid. wall is a solenoidal extension at the
    // node, gradient is d_n wall, strain is (grad V + grad V^T) n.
    Vec<T> normal, wall, gradient, strain;
    T distance, mu0, mu1, extension;
};
template<class T> struct WallSample {
    Vec<T> foot, shear;
    double valid;
};
// Sites are in the unit box or one periodic image. The unit normal
// points into the fluid. normalGradient is d_n p.
template<class T> struct PressureSite {
    Vec<T> point,normal;
    T normalGradient;
};
template<class T> struct PressureTrace {
    T pressure,normalGradient;
    double valid;
};
template<class T> __host__ __device__ T scalar(Dual x) {
    if constexpr(std::is_same_v<T,double>) return x.v;
    else return x;
}
template<class T> __host__ __device__ Vec<T> convert(Tangent v) {
    return {scalar<T>(v.x),scalar<T>(v.y),scalar<T>(v.z)};
}
template<class T> __device__ inline Vec<T> tangentialPart(Vec<T> v,Vec<T> n) {
    return v-n*dot(v,n);
}

// Maertens & Weymouth (2015), (16a,b). Only the auxiliary ghost layer
// extends beyond the kernel support. d>0 is fluid.
template<class T>
__device__ Boundary<T> moments(Boundary<T> b,T d,double eps,typename Vec<T>::Scalar depth=0) {
    constexpr double pi=3.14159265358979323846;
    if(value(depth)==0) depth=2*eps;
    b.mu0=0;
    b.mu1=0;
    b.extension=0;
    if(value(d)>=eps) { b.mu0=1; b.distance=d; return b; }
    if(value(d)<=-value(depth)) { b.distance=-depth; return b; }
    b.distance=d;
    if(value(d)<0) {
        T z=(d+depth)/eps;
        b.extension=value(z)>=1 ? T(1) : z*z*(3-2*z);
    }
    if(value(d)<=-eps) return b;
    T x=d/eps;
    // Near |x|=1 the two closed forms subtract O(y) terms to get
    // O(y^3). Integrate the series of (1-cos(pi*s))/2 on [0,y]
    // with weights 1 and 1-s so the moments stay nonnegative without clipping their tangents.
    if(fabs(value(x))>0.95) {
        T y=value(x)<0 ? 1+x : 1-x;
        T z=pi*pi*y*y;
        T term=0.25*z*y, m=0, m1=0;
        for(int k=1;k<=5;k++) {
            m=m+term/(2*k+1);
            m1=m1+term*(1./(2*k+1)-y/(2*k+2));
            term=term*(-z/((2*k+1)*(2*k+2)));
        }
        b.mu0=value(x)<0 ? m : 1-m;
        b.mu1=eps*m1;
        return b;
    }
    T s,c;
    if constexpr(std::is_same_v<T,double>) sincos(pi*x,&s,&c);
    else { s=arborflow::sine(pi*x); c=arborflow::cosine(pi*x); }
    b.mu0=0.5*(1+x+s/pi);
    b.mu1=eps*(0.25*(1-x*x)-(x*s+(1+c)/pi)/(2*pi));
    return b;
}
// Lauber et al. (2022), eq. 24. One finest leaf width is 2*eps.
// The input normal, gradient and strain refer to the signed mid-surface.
__host__ __device__ inline double membraneOffset(double eps) {
    return (1.+sqrt(3.))*eps;
}
template<class T>
__device__ Boundary<T> membraneMoments(Boundary<T> b,T signedDistance,double eps) {
    if(value(signedDistance)<0) {
        signedDistance=-signedDistance;
        b.normal=-b.normal;
        b.gradient=-b.gradient;
        b.strain=-b.strain;
    }
    return moments(b,signedDistance-membraneOffset(eps),eps);
}
template<class T>
using BoundaryLauncher=void (*)(Grid,const Frame*,double epsilon,const int* step,double dt,Boundary<T>*);
} // namespace arborflow::three
