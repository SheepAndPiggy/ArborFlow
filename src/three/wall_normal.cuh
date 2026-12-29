#pragma once
#include "basis.cuh"

namespace arborflow::three {

// An affine segment x(s)=x0+h*s*n with unit direction n. The plate
// is at GLL index 0 or 2. No assumptions about the world axes.
struct WallNormalLine {
    int end;

    // B vanishes at the nodes and has zero integral. Both endpoint
    // derivatives equal one. Thus Q1 divergence moments are unchanged.
    template<class T>
    __device__ static T bubble(T s) {return s*(1.-s)*(1.-2.*s);}

    __host__ __device__ static constexpr double bubbleSlope(int i) {
        return i==1 ? -.5 : 1.;
    }

    __host__ __device__ constexpr double derivative(int i,int j) const {
        return deriv(i,j)-bubbleSlope(i)*deriv(end,j);
    }

    // Keep the two tangential components quadratic. slope is h times
    // the prescribed normal strain, zero for a rigid no-slip plate.
    template<class T>
    __device__ Vec<T> evaluate(const Vec<T> (&u)[3],Vec<T> n,T s,T slope) const {
        auto v=u[0]*((1.-s)*(1.-2.*s))+u[1]*(4.*s*(1.-s))+u[2]*(s*(2.*s-1.));
        Vec<T> du{};
        for(int j=0;j<3;j++)du=du+u[j]*deriv(end,j);
        return v+n*(bubble(s)*(slope-dot(du,n)));
    }

    // For a no-slip wall, n.grad(u).n = -trace((I-n n^T) grad(w)).
    // The columns of grad(w) may come from any smooth wall-speed extension.
    template<class T>
    __device__ static T normalStrain(Vec<T> n,const Vec<T> (&columns)[3]) {
        T g=0.;
        for(int i=0;i<3;i++)g=g+n[i]*dot(n,columns[i])-columns[i][i];
        return g;
    }

    // Stationary affine cell, homogeneous slope. Return the correction
    // to h*dv/dt in the normal component. stress includes grad-div.
    // The stress lift is the mass transpose of the gradient change.
    // The skew pair uses a=B' m - mean(B' m), so constants and work
    // are both preserved. m remains the unmodified RT1 advector.
    template<class T>
    __device__ T rateCorrection(int i,const T (&v)[3],const T (&m)[3],const T (&stress)[3]) const {
        T dv=0.,avg=0.,avgV=0.,avgMV=0.,lift=0.;
        for(int j=0;j<3;j++) {
            double a=weight(j)*bubbleSlope(j);
            avg=avg+a*m[j];
            avgV=avgV+weight(j)*v[j];
            avgMV=avgMV+a*m[j]*v[j];
            dv=dv+deriv(end,j)*v[j];
            lift=lift+a*stress[j];
        }
        double d=deriv(end,i)/weight(i);
        return d*lift+.5*((bubbleSlope(i)*m[i]-avg)*dv-d*(avgMV-avg*avgV));
    }
};
} // namespace arborflow::three
