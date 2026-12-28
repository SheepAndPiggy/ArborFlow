#pragma once
#include "basis.cuh"
#include <OctreeNeighbors.cuh>
#include <arborflow/three/boundary.cuh>

namespace arborflow::three {
// Diagnostic only. Search one kernel width plus half a Q2 nodal
// subcell diagonal inside the wall. Read the nearest GLL weight in
// the actual containing leaf. Never alter the surface or the mask.
template<class T>
__device__ double inwardWeight(Grid g,const Boundary<T>* band,double epsilon,int k) {
    const auto& b=band[k];
    double d=value(b.distance);
    if(d<0 || d>=epsilon) return -1;
    auto n=value(b.normal);
    if(!(dot(n,n)>.5)) return -1;
    const auto& cell=g.cells[k/nodes];
    Point p=cell.node(k%nodes)-n*(d+epsilon+.25*sqrt(3.)*cell.h);
    unsigned units=g.roots<<(g.unitLevel-1),id[3];
    for(int a=0;a<3;a++) {
        double length=a==2 ? g.span() : 1.;
        p[a]-=floor(p[a]/length)*length;
        id[a]=min(unsigned(p[a]*units),(g.axisRoots(a)<<(g.unitLevel-1))-1);
    }
    int c=octree::findLeaf(g.codes,g.count,morton::encode(id[0],id[1],id[2]));
    auto q=(p-g.cells[c].lo)*(2./g.cells[c].h);
    int j=0;
    for(int a=0;a<3;a++) j+=stride(a)*max(0,min(2,__double2int_rn(q[a])));
    return value(band[c*nodes+j].mu0);
}

template<class T>
void measure(Grid g,const Frame* frame,double epsilon,Boundary<T>* b);
template<class T>
void mobility(Grid g,const Boundary<T>* b,T* fluid,double* w,double* dw,double floor=minimumMobility);
template<class T>
void immerse(Grid g,const Boundary<T>* b,const Vec<T>* freeFlow,Vec<T>* immersed,const T* scale=nullptr);
template<class T>
void fluidSupport(Grid g,double epsilon,const Boundary<T>* band,T* support);
template<class T>
void recover(Grid g,double epsilon,int resolution,const Boundary<T>* band,
             const T* support,const Vec<T>* projected,Vec<T>* physical,double gap=1,double shift=0,
             const unsigned char* visible=nullptr);
template<class T>
void shear(Grid g,double epsilon,int resolution,const Boundary<T>* band,
           const T* support,const Vec<T>* projected,T viscosity,WallSample<T>* out,double gap=1,double shift=0,
           const unsigned char* visible=nullptr);
} // namespace arborflow::three
