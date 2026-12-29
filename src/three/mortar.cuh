#pragma once
#include "les.cuh"

namespace arborflow::three {
// A coarse oriented face owns 9 large and 4*9 small trace nodes.
constexpr int mortarSize=45;
__device__ inline int liftId(const Face& f,int t) {
    return f.mortar*mortarSize+(f.piece==4 ? 0 : 9*(f.piece+1))+t;
}
__device__ inline int faceNode(int c,int f,int t) {
    return nodes*c+node(f/2,2*(f%2),t%3,t/3);
}
__device__ inline int faceIndex(int k,int axis) {
    return coordinate(k,tangential(axis,0))+3*coordinate(k,tangential(axis,1));
}
__device__ inline double fromLarge(int q,int small,int big) {
    return prolong(q&1,small%3,big%3)*prolong(q>>1,small/3,big/3);
}
__device__ inline double toLarge(int q,int big,int small) {
    return restrictFace(q&1,big%3,small%3)*restrictFace(q>>1,big/3,small/3);
}
template<class T>
void mortarJumps(Grid g,const Vec<T>* u,Vec<T>* lifts);
// Consumes the jumps produced above for this velocity, replacing
// them in-place with the strong-form face corrections. A positive
// penaltyScale is 6/min(hn) on a fixed layered interface. Other
// geometries use their existing 12/h_coarse cubic scaling.
template<class T>
void mortarRates(Grid g,const Vec<T>* u,const Vec<T>* flow,const Stress<T>* stress,
                 T viscosity,Vec<T>* lifts,bool smooth=false,double penaltyScale=0.);
} // namespace arborflow::three
