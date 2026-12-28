#pragma once
#include "enrichment.cuh"
#include "visibility.cuh"
#include <OctreeNeighbors.cuh>
#include <math_constants.h>

namespace arborflow::three::enrichment {
enum class BandStatus { Invalid, Valid, Blocked, Overflow, Outside };

template<class T,int capacity> struct Band {
    T end[capacity]; // right endpoints of contiguous segments from d=0
    int count;
    BandStatus status;
};

#if __has_include(<SurfaceQueries3D.cuh>)
// One thread per material point, with a unit normal into the fluid.
// The full ray must be visible before any interval is aggregated. The
// ray stays in the root box; never silently clip it to a periodic seam.
template<class T,int capacity>
__device__ Band<T,capacity> partition(Grid g,Visibility view,Vec<T> foot,Vec<T> normal,
                                      T reach,double minimum) {
    Band<T,capacity> band{};
    band.status=BandStatus::Invalid;
    double length=value(reach);
    auto p=value(foot),n=value(normal);
    if(!(length>=minimum && length<=1. && minimum>0. &&
         fabs(dot(n,n)-1.)<1.e-10)) return band;
    auto end=p+n*length;
    for(int j=0;j<3;j++) {
        double limit=j==2 ? g.span() : 1.;
        if(!(p[j]>=0 && end[j]>=0 && p[j]<=limit && end[j]<=limit)) {
            band.status=BandStatus::Outside;
            return band;
        }
    }
    if(view.wall.triangleCount && visibleProbes(view,p,n,length,0.)!=3) {
        band.status=BandStatus::Blocked;
        return band;
    }
    unsigned units=g.roots<<(g.unitLevel-1);
    T cursor=0.,kept=0.;
    while(value(cursor)<length) {
        // Look a few ulps ahead to select the forward leaf on shared
        // faces. Use the exact face coordinate for the physical cut.
        Point x=p+n*fmin(length,value(cursor)+128*DBL_EPSILON);
        unsigned id[3];
        for(int j=0;j<3;j++)
            id[j]=min(unsigned(fmax(0.,x[j]*units)),(g.axisRoots(j)<<(g.unitLevel-1))-1);
        auto key=morton::encode(id[0],id[1],id[2]);
        auto cell=g.cells[octree::findLeaf(g.codes,g.count,key)];
        T next=reach;
        for(int j=0;j<3;j++) if(n[j]!=0.) {
            double edge=cell.lo[j]+(n[j]>0 ? cell.h : 0.);
            T hit=(edge-foot[j])/normal[j];
            if(value(hit)<value(next)) next=hit;
        }
        if(!(value(next)>value(cursor))) return band;
        cursor=next;
        // Merge short cuts forward. Also absorb any small final sliver
        // before committing this endpoint, keeping the total reach exact.
        if(value(next-kept)<minimum && value(next)<length) continue;
        if(value(reach-next)<minimum) next=cursor=reach;
        if(band.count==capacity) {
            band.status=BandStatus::Overflow;
            return band;
        }
        band.end[band.count++]=kept=next;
    }
    band.status=BandStatus::Valid;
    return band;
}
#endif

// Signed traction for a steady normal column with prescribed relative
// outer velocity. One full warp per column. The material law returns the
// physical kinematic diffusivity at each quadrature site. A constant
// source gives the continuous inter-element flux tau + source*d.
template<Space space,class T,int capacity,class Material>
__device__ T traction(const Band<T,capacity>& band,T inverseLength,Material diffusivity,
                      T source,T deltaU) {
    if(band.status!=BandStatus::Valid || band.count<=0) return T(CUDART_NAN);
    T a=0.,compliance=0.,load=0.;
    double x=normal_rule::quadrature().x;
    for(int j=0;j<band.count;j++) {
        T h=band.end[j]-a;
        T k=diffusivity(a+h*x);
        if(!__all_sync(0xffffffff,value(k)>0 && isfinite(value(k)))) return T(CUDART_NAN);
        auto r=element<space>(a,h,inverseLength,k);
        compliance=compliance+h*r.mean;
        load=load+h*(a*r.mean+h*r.first);
        a=band.end[j];
    }
    return (deltaU-source*load)/compliance;
}

// Special case K = nu * r. The exact derivative (tau + S*d)/K is in
// the enriched span, so the condensed coefficients are just two
// quadrature moments. Do not use this for independently supplied K.
template<class T> struct Moments { T compliance,load; };
template<class T,int capacity>
__device__ Moments<T> matchedMoments(const Band<T,capacity>& band,T inverseLength) {
    if(band.status!=BandStatus::Valid || band.count<=0 || !(value(inverseLength)>=0.))
        return {T(CUDART_NAN),T(CUDART_NAN)};
    T a=0.,compliance=0.,load=0.;
    auto [x,w]=normal_rule::quadrature();
    for(int j=0;j<band.count;j++) {
        T h=band.end[j]-a,d=a+h*x;
        T term=h*w/ratio(d*inverseLength);
        compliance=compliance+term;
        load=load+term*d;
        a=band.end[j];
    }
    return {normal_rule::sum(compliance),normal_rule::sum(load)};
}
template<class T,int capacity>
__device__ T matchedTraction(const Band<T,capacity>& band,T inverseLength,T nu,T source,T deltaU) {
    if(!(value(nu)>0.)) return T(CUDART_NAN);
    auto m=matchedMoments(band,inverseLength);
    return (deltaU*nu-source*m.load)/m.compliance;
}
} // namespace arborflow::three::enrichment
