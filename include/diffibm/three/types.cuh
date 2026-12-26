#pragma once
#include <diffibm/types.cuh>
#include <cstdint>

namespace diffibm::three {
template<class T> struct Vec {
    using Scalar=T;
    T x,y,z;
    __host__ __device__ T& operator[](int i) { return i==0 ? x : i==1 ? y : z; }
    __host__ __device__ const T& operator[](int i) const { return i==0 ? x : i==1 ? y : z; }
};
using Point=Vec<double>;
using Tangent=Vec<Dual>;

template<class T> __device__ inline Vec<T> operator+(Vec<T> a, Vec<T> b) {
    return {a.x+b.x,a.y+b.y,a.z+b.z};
}
template<class T> __device__ inline Vec<T> operator-(Vec<T> a, Vec<T> b) {
    return {a.x-b.x,a.y-b.y,a.z-b.z};
}
template<class T> __device__ inline Vec<T> operator-(Vec<T> v) {
    return {-v.x,-v.y,-v.z};
}
template<class T> __device__ inline Vec<T> operator*(Vec<T> a, typename Vec<T>::Scalar b) {
    return {a.x*b,a.y*b,a.z*b};
}
template<class T> __device__ inline T dot(Vec<T> a, Vec<T> b) {
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
template<class T> __device__ inline Vec<T> cross(Vec<T> a, Vec<T> b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
__device__ inline double value(double a) { return a; }
__device__ inline double value(Dual a) { return a.v; }
__device__ inline double tangent(double) { return 0; }
__device__ inline double tangent(Dual a) { return a.d; }
__device__ inline double root(double a) { return sqrt(a); }
using diffibm::root;
template<class T> __device__ inline Point value(Vec<T> a) {
    return {value(a.x),value(a.y),value(a.z)};
}
template<class T> __device__ inline Point tangent(Vec<T> a) {
    return {tangent(a.x),tangent(a.y),tangent(a.z)};
}

// Unit periodic domain. One root has level 1, each split produces 8 leaves.
struct GridOptions {
    int roots=8, level=3;
    unsigned layers=2;
};
struct Body {
    Point origin{0.375,0.5,0.5};
    Dual radius=0.125, speed=0.45, heave=0.035, spin=1, stretch=0.1;
    double frequency=1;
    Dual bend=0; // spanwise mode coefficient for imported surfaces
};
struct Frame {
    Tangent center, axes, velocity;
    Dual cosine, sine, spin, rate, bend, bendRate;
};
struct Cell {
    Point lo;
    double h;
    __host__ __device__ Point node(int k) const {
        return {lo.x+0.5*h*(k%3),lo.y+0.5*h*(k/3%3),lo.z+0.5*h*(k/9)};
    }
};
// One entry for each oriented face (x-, x+, y-, y+, z-, z+).
// Whole=-1, fine-to-coarse quadrant=0..3, split into four neighbors=4.
struct Face {
    int neighbor[4];
    int piece, mortar;
    __host__ __device__ int count() const { return piece==4 ? 4 : 1; }
};
struct Grid {
    int count;
    const Cell* cells;
    const Face* faces;
    const std::uint64_t* codes;
    const std::uint8_t* levels;
    const std::uint8_t* flags;
    unsigned unitLevel, roots;
    const int* mortars; // coarse oriented face IDs
    int mortarCount;
    // Optional exact geometric coincidences. DG unknowns always keep
    // separate entries, including the normal jump of every trace.
    const int *representatives,*nextTrace;
    int locations;
    __device__ int representative(int i) const { return representatives ? representatives[i] : i; }
    __device__ int next(int k) const { return nextTrace ? nextTrace[k] : -1; }
    __host__ __device__ const Face& face(int c, int f) const { return faces[6*c+f]; }
};
} // namespace diffibm::three
