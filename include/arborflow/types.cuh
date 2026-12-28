#pragma once
#include <cuda_runtime.h>

namespace arborflow {
// One user-chosen directional derivative. All solver arithmetic runs on device.
struct Dual {
    double v, d;
    __host__ __device__ constexpr Dual(double value=0, double tangent=0) : v(value), d(tangent) {}
};
__device__ inline Dual operator+(Dual a, Dual b) { return {a.v+b.v,a.d+b.d}; }
__device__ inline Dual operator-(Dual a, Dual b) { return {a.v-b.v,a.d-b.d}; }
__device__ inline Dual operator-(Dual a) { return {-a.v,-a.d}; }
__device__ inline Dual operator*(Dual a, Dual b) { return {a.v*b.v,a.d*b.v+a.v*b.d}; }
__device__ inline Dual operator/(Dual a, Dual b) {
    double q=a.v/b.v;
    return {q,(a.d-q*b.d)/b.v};
}
__device__ inline Dual root(Dual a) {
    double r=sqrt(a.v);
    return {r,0.5*a.d/r};
}
__device__ inline Dual sine(Dual a) { return {sin(a.v),cos(a.v)*a.d}; }
__device__ inline Dual cosine(Dual a) { return {cos(a.v),-sin(a.v)*a.d}; }
__device__ inline Dual exponential(Dual a) { return {exp(a.v),exp(a.v)*a.d}; }

template<class T> struct Pair { T x, y; };
using Velocity=Pair<Dual>;
using Vector=Pair<double>;
__device__ inline Velocity operator+(Velocity a, Velocity b) { return {a.x+b.x,a.y+b.y}; }
__device__ inline Velocity operator-(Velocity a, Velocity b) { return {a.x-b.x,a.y-b.y}; }
__device__ inline Velocity operator*(Velocity a, Dual b) { return {a.x*b,a.y*b}; }
__device__ inline Dual norm2(Velocity a) { return a.x*a.x+a.y*a.y; }

struct Motion {
    Dual radius=0.14, speed=0.7, heave=0.045, spin=2, stretch=0.15;
    double x0=0.83, y0=0.5, frequency=1;
};
struct Cell {
    double x,y,h; // lower left and side length
    int neighbor[4]; // x-, x+, y-, y+
};
struct Boundary {
    Dual distance, mu0, mu1, extension;
    Velocity normal, wall, wallNormalDerivative;
    Dual wallStrain; // t . (grad V + grad V^T) n, t = (-n.y,n.x)
};
} // namespace arborflow
