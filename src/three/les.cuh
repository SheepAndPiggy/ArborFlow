#pragma once
#include "basis.cuh"

namespace diffibm::three {
template<class T> struct Gradient {
    // column j = d u / d x_j
    Vec<T> col[3];
};
template<class T> struct Symmetric {
    T xx, yy, zz, xy, xz, yz;
    __device__ Vec<T> column(int i) const {
        if(i==0) return {xx,xy,xz};
        if(i==1) return {xy,yy,yz};
        return {xz,yz,zz};
    }
    __device__ T square() const {
        return xx*xx+yy*yy+zz*zz+2*(xy*xy+xz*xz+yz*yz);
    }
    __device__ Symmetric scaled(T alpha) const {
        return {xx*alpha,yy*alpha,zz*alpha,xy*alpha,xz*alpha,yz*alpha};
    }
};
template<class T> __device__ Symmetric<T> strain(const Gradient<T>& g) {
    auto a=g.col[0], b=g.col[1], c=g.col[2];
    return {a.x,b.y,c.z,(a.y+b.x)*0.5,(a.z+c.x)*0.5,(b.z+c.y)*0.5};
}
template<class T> __device__ T safeSqrt(T x) {
    if(value(x)<=0) return T(0);
    return root(x);
}

// WALE uses the traceless symmetric part of G*G, not G^T*G. Form
// fractional powers by roots to propagate a directional derivative.
// The quiescent state has zero stress and is assigned zero viscosity tangent.
template<class T>
__device__ T wale(const Gradient<T>& g,T strain2,double h,typename Vec<T>::Scalar cw) {
    Gradient<T> square{};
    for(int d=0;d<3;d++)
        square.col[d]=g.col[0]*g.col[d].x+g.col[1]*g.col[d].y+g.col[2]*g.col[d].z;
    auto dev=strain(square);
    T mean=(dev.xx+dev.yy+dev.zz)/3.;
    dev.xx=dev.xx-mean;
    dev.yy=dev.yy-mean;
    dev.zz=dev.zz-mean;
    T d2=dev.square();
    if(value(d2)==0) return T(0);
    T d=safeSqrt(d2);
    T scale=cw*(h/3);
    return scale*scale*d2*d/(strain2*strain2*safeSqrt(strain2)+d2*safeSqrt(d));
}

// Consistent divergence and normal-continuity stabilization. Terms enter
// the explicit residual, not the Poisson solve or the SGS viscosity.
constexpr double stabilization=0.25;
template<class T>
__device__ T normalPenalty(Vec<T> a,Vec<T> b) {
    return stabilization*safeSqrt(0.5*(dot(a,a)+dot(b,b))+1e-24);
}

template<class T> struct Stress {
    Symmetric<T> tau;
    T eddy;
    T strain2;
    T gradDiv;
};
} // namespace diffibm::three
