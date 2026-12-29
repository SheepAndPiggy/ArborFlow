#pragma once
#include "modal.cuh"

namespace arborflow::three::sharp {
constexpr int np=8;
template<class T> struct Block {
    Vec<T> a[np][nodes];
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
};

// The velocity unknowns are in physical mass orthonormal coordinates.
// K=L^-1 B^T; the pressure operator is applied as K^T(K q), not assembled.
// Pressure modes use xyz bits, constant first. Boundary normal data enter
// the prescribed RHS, never the pressure stencil.
template<class T> class Gradient {
public:
    Coupling<T> build(Space<T> space);
private:
    gpu::DeviceArray<int> count_,start_,reverse_;
    gpu::DeviceArray<Link> link_;
    gpu::DeviceArray<Block<T>> block_;
    gpu::DeviceArray<std::byte> temp_;
};

template<class T,class V> void gradient(Coupling<T> op,const V* p,Vec<V>* g);
template<class T,class V> void divergence(Coupling<T> op,const Vec<V>* u,V* b);

} // namespace arborflow::three::sharp
