#pragma once
#include "kinematics.cuh"

namespace arborflow::three {
// For a smooth bend |width/mid| <= .0025. The distance decrease
// is at most 3|width|/16, below 0.00047 of the nearer distance.
__host__ __device__ inline double sheetReach(double active,bool bending) {
    return bending ? active*1.0005 : active;
}
// The generator supplies a spanwise, y-only displacement in original
// vertex order. Between two consecutive section planes the surface and
// its solenoidal extension use the same linear function of z.
struct SpanMode {
    const double *z,*amp;
    int count;
    __device__ int section(double t) const {
        int lo=0,hi=count;
        while(lo+1<hi) {
            int j=(lo+hi)/2;
            if(t<z[j]) hi=j;
            else lo=j;
        }
        return lo;
    }
    __device__ double2 evaluate(double t) const {
        int i=section(t);
        if(t<z[0] || i==count-1) return {amp[i],0};
        double slope=(amp[i+1]-amp[i])/(z[i+1]-z[i]);
        if(i && t==z[i]) {
            // Symmetric derivative on a spanwise crease.
            double left=(amp[i]-amp[i-1])/(z[i]-z[i-1]);
            return {amp[i],.5*(left+slope)};
        }
        return {amp[i]+(t-z[i])*slope,slope};
    }
};
// dV/dz = (Bdot/a) phi'(z) R e_y. As z is unchanged by the
// in-plane rotation and stretch, the added velocity has zero trace.
__device__ inline Tangent bendRate(const Frame& f,Dual shape) {
    return rotate({0,shape*f.bendRate*f.axes.z/f.axes.x,0},f.cosine,f.sine);
}
} // namespace arborflow::three
