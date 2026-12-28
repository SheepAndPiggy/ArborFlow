#pragma once
#include "normal_rule.cuh"

namespace arborflow::three::enrichment {
// Local normal coordinate t in [0,1]. Derivatives of the velocity basis
// are 1, 2t-1, nu/nu_ref, t*nu/nu_ref. Only the last two depend on the
// reference profile. The actual diffusion coefficient enters separately.
template<class T>
__device__ inline T ratio(T yPlus) {
    T d=normal_rule::damping(yPlus);
    return 1.+.41*yPlus*d*d;
}

template<class T> struct Response {
    T mean,first; // change in velocity per unit constant / linear flux
    T left,gradient; // left-end slope per unit constant / linear flux
    std::int64_t rank;
};

enum class Space { Q2, Q4, Enriched };

// One warp solves an element. nu is the physical diffusivity at each
// quadrature point, independent of the reference inverse length scale.
// For stress L + R*t, a velocity jump is h*(mean*L + first*R).
// This is static condensation of the bubble modes in the gradient norm.
template<Space space,class T>
__device__ Response<T> element(T start,T h,T inverseLength,T nu) {
    using normal_rule::sum;
    auto [x,w]=normal_rule::quadrature();
    constexpr int n=space==Space::Q2 ? 2 : 4;
    T weight=nu*w;
    T q[n],left[n];
    q[0]=1.; q[1]=2.*x-1.;
    left[0]=1.; left[1]=-1.;
    if constexpr(space==Space::Enriched) {
        q[2]=1./ratio((start+h*x)*inverseLength);
        q[3]=q[2]*x;
        left[2]=1./ratio(start*inverseLength);
        left[3]=0.;
    } else if constexpr(space==Space::Q4) {
        double t=2*x-1.;
        q[2]=.5*(3*t*t-1.);
        q[3]=.5*t*(5*t*t-3.);
        left[2]=1.;
        left[3]=-1.;
    }
    Response<T> out{};
    #pragma unroll
    for(int j=0;j<n;j++) {
        T raw=sum(weight*q[j]*q[j]);
        // Twice-modified Gram-Schmidt in the energy inner product.
        // Apply the same operations to the endpoint derivative.
        #pragma unroll
        for(int pass=0;pass<2;pass++) {
            #pragma unroll
            for(int i=0;i<j;i++) {
                T a=sum(weight*q[i]*q[j]);
                q[j]=q[j]-a*q[i];
                left[j]=left[j]-a*left[i];
            }
        }
        T norm=sum(weight*q[j]*q[j]);
        // The extra modes duplicate the polynomial basis as Re -> 0.
        // Rank is fixed for the directional derivative of this branch.
        if(j>=2 && value(norm)<=1.e-12*value(raw)) {
            q[j]=left[j]=0.;
            continue;
        }
        T inv=1./root(norm);
        q[j]=q[j]*inv;
        left[j]=left[j]*inv;
        T a=sum(w*q[j]), b=sum(w*x*q[j]);
        out.mean=out.mean+a*a;
        out.first=out.first+a*b;
        out.left=out.left+a*left[j];
        out.gradient=out.gradient+b*left[j];
        ++out.rank;
    }
    return out;
}
} // namespace arborflow::three::enrichment
