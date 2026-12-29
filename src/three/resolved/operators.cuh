#pragma once
#include "grid.cuh"
#include "three/mixed.cuh"

namespace arborflow::three::resolved {

template<class T> void conform(Mesh m,Vec<T>* v);
// The input must already satisfy conform() and strong wall conditions.
template<class T> void projectedTransport(Mesh m,const Vec<T>* u,Vec<T>* flow);

// Rectangular DG operators. Homogeneous velocity values are eliminated
// on both plates. The velocity supplied to B must satisfy these traces.
__device__ inline Point grad(Mesh m,const Pressure* p,int c,int k) {
    const auto& l=m.layer(c);
    if(l.fixed(k)) return {};
    Point v;
    for(int a=0;a<3;a++) {
        auto t=gradientLine(m.links,p,c,a,coordinate(k,a));
        v[a]=l.inv[a]*t.eval(coordinate(k,tangential(a,0))-1.,
                              coordinate(k,tangential(a,1))-1.);
    }
    return v;
}
template<class T>
__device__ Pressure negativeDivergence(Mesh m,const Vec<T>* u,int c,bool derivative=false) {
    Pressure b{};
    auto& l=m.layer(c);
    for(int a=0;a<3;a++) {
        auto lo=normalTrace(m.links,u,c,a,0),hi=normalTrace(m.links,u,c,a,1);
        auto mid=meanTrace(u,c,a);
        double area=l.volume*l.inv[a];
        for(int t=0;t<4;t++) {
            auto v=lo.v[t]-hi.v[t];
            auto d=2.*mid.v[t]-lo.v[t]-hi.v[t];
            b.v[index(a,t,0)]+=area*(derivative ? tangent(v) : value(v));
            b.v[index(a,t,1)]+=area*rt3*(derivative ? tangent(d) : value(d));
        }
    }
    return b;
}
} // namespace arborflow::three::resolved
