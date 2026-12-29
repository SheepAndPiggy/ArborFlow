#pragma once
#include "modal.cuh"
#include <type_traits>

namespace arborflow::three::sharp {
constexpr int np=8;
constexpr int extended=np+3;
template<class T,int N=np> struct Block {
    Vec<T> a[N][nodes];
};
template<class T> struct Weights {
    Vec<T> w[np];
};
struct Link {
    int peer;       // other group
    int incidence;  // signed id+1; zero for the diagonal block
    int reverse;    // location of the transpose incidence
};

template<class T> struct Coupling {
    Space<T> space;
    const int* start;
    const Link* link;
    const Block<T>* block;
    int blocks;
    const Block<T,3>* square=nullptr;
    const Weights<T>* recovery=nullptr;
    __host__ __device__ int width() const {return square ? extended:np;}
};

// Coefficients of xi_d^2 - 2*m_d*xi_d, with m the volume centroid in
// these coordinates. No new independent pressure unknowns are added.
template<class T,class V>
__device__ Vec<V> curvature(const Coupling<T>& g,int c,const V* p) {
    Vec<V> sum{};
    if(g.recovery)for(int r=g.start[c];r<g.start[c+1];r++) {
        auto& w=g.recovery[r];
        int i=g.link[r].peer*np;
        for(int k=1;k<np;k++) {
            if constexpr(std::is_same_v<V,double>)sum=sum+value(w.w[k])*p[i+k];
            else sum=sum+w.w[k]*p[i+k];
        }
    }
    return sum;
}

// The velocity unknowns are in physical mass orthonormal coordinates.
// K=L^-1 B^T; the pressure operator is applied as K^T(K q), not assembled.
// Pressure modes use xyz bits, constant first. Boundary normal data enter
// the prescribed RHS, never the pressure stencil.
template<class T> class Gradient {
public:
    Coupling<T> build(Space<T> space,bool quadratic=false);
private:
    gpu::DeviceArray<int> count_,start_,reverse_;
    gpu::DeviceArray<Link> link_;
    gpu::DeviceArray<Block<T>> block_;
    gpu::DeviceArray<Block<T,3>> square_;
    gpu::DeviceArray<Weights<T>> recovery_;
    gpu::DeviceArray<std::byte> temp_;
};

// The recovery and its transpose use extended entries per cell, while
// pressure solves still have np independent unknowns per cell.
template<class T,class V> void expandPressure(Coupling<T> op,const V* p,V* q);
template<class T,class V> void restrictPressure(Coupling<T> op,const V* q,V* p);
template<class T,class V> void gradient(Coupling<T> op,const V* p,Vec<V>* g,V* scratch=nullptr);
template<class T,class V> void divergence(Coupling<T> op,const Vec<V>* u,V* b,V* scratch=nullptr);

} // namespace arborflow::three::sharp
