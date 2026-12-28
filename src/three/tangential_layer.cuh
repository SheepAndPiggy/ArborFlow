#pragma once
#include "normal_band.cuh"

namespace arborflow::three::enrichment {
// In zero pressure gradient the ramp spans the entire observation
// interval. This avoids differentiating a singular cube root at zero.
__device__ inline double cubeRoot(double x) { return cbrt(x); }
__device__ inline Dual cubeRoot(Dual x) {
    double r=cbrt(x.v);
    return {r,x.d/(3*r*r)};
}
template<class T>
__device__ T rampLength(T nu,T gradientSquared,T outer) {
    if(value(gradientSquared)==0.) return outer;
    T d=4.*nu/cubeRoot(nu*root(gradientSquared));
    return value(d)<value(outer) ? d : outer;
}

// Projected vectors are in a common tangent plane. In a locally flat
// column take K=nu*r and d(tau)/dy=G+C min(y/d,1). G is known. The
// residual acceleration C and the signed traction are independent
// vectors. The quadrature splits at the ramp and measurement heights.
template<class T> struct WallResponse {
    Vec<T> shear,acceleration;
};

template<class T,int capacity>
__device__ WallResponse<T> twoHeight(const Band<T,capacity>& b,T inverseLength,T nu,
                                    T inner,T ramp,Vec<T> g,Vec<T> near,Vec<T> far) {
    Vec<T> nan{T(CUDART_NAN),T(CUDART_NAN),T(CUDART_NAN)};
    if(b.status!=BandStatus::Valid || b.count<=0 || b.count>capacity ||
       !(value(nu)>0. && value(inverseLength)>=0. && value(ramp)>0. &&
         value(inner)>0. && value(inner)<value(b.end[b.count-1]))) return {nan,nan};
    auto [x,w]=normal_rule::quadrature();
    Vec<T> low{},high{};
    T start=0.;
    for(int j=0;j<b.count;j++) {
        T end=b.end[j];
        if(!(value(end)>value(start) && isfinite(value(end)))) return {nan,nan};
        while(value(start)<value(end)) {
            T next=end;
            if(value(start)<value(inner) && value(inner)<value(next)) next=inner;
            if(value(start)<value(ramp) && value(ramp)<value(next)) next=ramp;
            T h=next-start,y=start+h*x;
            T a=w*h/ratio(y*inverseLength);
            T c=value(start)<value(ramp) ? y*y/(2.*ramp) : y-.5*ramp;
            auto& part=value(start)<value(inner) ? low : high;
            part=part+Vec<T>{a,a*(y-c),a*c};
            start=next;
        }
    }
    for(int j=0;j<3;j++) {
        low[j]=normal_rule::sum(low[j]);
        high[j]=normal_rule::sum(high[j]);
    }
    // The columns multiply wall stress and outer residual (G+C).
    T det=low.x*high.z-high.x*low.z;
    if(!(value(det)>1.e-12*value(low.x*high.z))) return {nan,nan};
    Vec<T> u=near*nu-g*low.y,v=(far-near)*nu-g*high.y;
    return {(u*high.z-v*low.z)*(1./det),(v*low.x-u*high.x)*(1./det)-g};
}
} // namespace arborflow::three::enrichment
