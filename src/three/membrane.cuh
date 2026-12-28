#pragma once
#include "basis.cuh"
#include <arborflow/three/boundary.cuh>

namespace arborflow::three::sheet {
// Raised cosine on the exterior interval 0 < d < h. Coordinates
// are in units of epsilon=h/2, with d=0 at the numerical face.
template<class T> __device__ inline T window(T d) {
    if(value(d)<=0 || value(d)>=2) return 0.;
    if constexpr(std::is_same_v<T,double>) return .5*(1.-cos(pi*d));
    else return .5*(1.-arborflow::cosine(pi*d));
}

// Missing integral between the material and numerical walls along
// a line of Q2 nodes. Fit the actual GLL quadrature, including both
// traces of a shared vertex. step=|n.axis| is in (1/2,1].
template<class T>
__device__ T coefficient(T d,T step,int midpoint,bool linear) {
    double a=membraneOffset(1.);
    // End at a vertex outside the correction. j<=-6 contributes
    // nothing. Changing the upper vertex adds an exact linear integral.
    int last=4+midpoint;
    T s=a+d+last*step;
    T missing=linear ? .5*s*s : s;
    T mass=0.;
    for(int j=-5;j<=last;j++) {
        T v=d+j*step;
        if(value(v)<=-1.) continue;
        T f=linear ? a+v : T(1.);
        if(value(v)<1.) {
            auto b=moments(Boundary<T>{},v,1.);
            f=f*b.mu0+(linear ? b.mu1 : T(0.));
        }
        T q=step*((j==last ? 1. : (j+midpoint)&1 ? 4. : 2.)/3.);
        missing=missing-q*f;
        mass=mass+q*f*window(v);
    }
    return missing/mass;
}

// For a planar axial sheet this exactly restores the selected moment.
// Average the line fits smoothly instead of switching the active axis
// as the sheet rotates. At least one squared component is >=1/3.
template<class T>
__device__ T multiplier(const Boundary<T>& b,double eps,int node,bool linear) {
    T d=b.distance/eps;
    if(value(d)<=0 || value(d)>=2) return 1.;
    T sum=0.,norm=0.;
    for(int a=0;a<3;a++) {
        T n=b.normal[a],weight=n*n-.25;
        if(value(weight)<=0) continue;
        weight=weight*weight;
        auto fit=coefficient(d,value(n)<0 ? -n : n,coordinate(node,a)&1,linear);
        sum=sum+weight*fit;
        norm=norm+weight;
    }
    return value(norm)>0 ? 1.+window(d)*(sum/norm) : T(1.);
}

template<class T>
void prepare(Grid g,const Boundary<T>* band,double eps,bool linear,T* scale,double* w,double* dw);
template<class T>
void recoverProjection(int n,const Boundary<T>* band,const T* scale,const Vec<T>* u,Vec<T>* out);
} // namespace arborflow::three::sheet
