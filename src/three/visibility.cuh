#pragma once
#include <arborflow/three/boundary.cuh>
#include <SurfaceData.hpp>
#if __has_include(<SurfaceQueries3D.cuh>)
#include <SurfaceQueries3D.cuh>
#endif

namespace arborflow::three {
// A posed triangle mesh and the distance to its effective BDIM wall.
// The geometry remains valid until the next update. Counts are indexed
// by distinct physical locations, not by duplicated DG traces.
struct Visibility {
    surface::LbvhView wall{};
    double halfWidth=0;
    const unsigned char* counts=nullptr;
};

#if __has_include(<SurfaceQueries3D.cuh>)
struct ImageRange {
    int lo[3],hi[3];
    __device__ ImageRange(const surface::BoxF& box,Point a,Point b) {
        for(int j=0;j<3;j++) {
            lo[j]=int(ceil(__dsub_rd(box.lo[j],fmax(a[j],b[j]))));
            hi[j]=int(floor(__dsub_ru(box.hi[j],fmin(a[j],b[j]))));
        }
    }
};
// In one image of a closed, outward-oriented solid, two exits
// require an entry in between. Prove the absence of any possible
// entry using the conservative hull of the entire segment. This is
// used only when an outward crossing can be discarded. A grazing
// or conflicting triangle falls through to the exact ray queries.
__device__ inline bool onlyExits(surface::LbvhView wall,const double* a,const double* b,Point n) {
    if(!wall.normals || wall.triangleCount<=0) return false;
    float lo[3],hi[3];
    for(int k=0;k<3;k++) {
        lo[k]=__double2float_rd(fmin(a[k],b[k]));
        hi[k]=__double2float_ru(fmax(a[k],b[k]));
    }
    int stack[surface::kLbvhStackSize],top=1;
    stack[0]=0;
    int first=wall.triangleCount-1;
    while(top) {
        int id=stack[--top];
        auto& box=wall.boxes[id];
        bool overlap=true;
        for(int k=0;k<3;k++) overlap=overlap && box.hi[k]>=lo[k] && box.lo[k]<=hi[k];
        if(!overlap) continue;
        if(id<first) {
            stack[top++]=wall.right[id];
            stack[top++]=wall.left[id];
        } else {
            auto m=wall.normals[id-first].v;
            if(!(n.x*m[0]+n.y*m[1]+n.z*m[2]>.25))return false;
        }
    }
    return true;
}
// Count visible probes starting at the actual wall, even if the two
// artificial pressure bands overlap. Test every intersected periodic
// image, without wrapping the endpoints independently.
// solidGhost requires geometric face normals and a closed, oriented solid.
template<bool cull=true>
__device__ inline int visibleProbes(Visibility view,Point foot,Point n,double r,double h,bool solidGhost=false) {
    double far=r+2*h;
    Point end=foot+n*far;
    auto images=ImageRange(view.wall.boxes[0],foot,end);
    double first=2.;
    // Offset the ray itself (not just tMin) so that a nearly coplanar
    // origin does not trigger a slow exact predicate on every first hit.
    // The tolerance is in absolute coordinates of the unit box.
    double tol=64*DBL_EPSILON/far;
    auto start=foot+n*(tol*far);
    for(int i=images.lo[0];i<=images.hi[0];i++)
        for(int j=images.lo[1];j<=images.hi[1];j++)
            for(int k=images.lo[2];k<=images.hi[2];k++) {
                double a[3]={start.x+i,start.y+j,start.z+k};
                double b[3]={end.x+i,end.y+j,end.z+k};
                if constexpr(cull) {
                    if(solidGhost && onlyExits(view.wall,a,b,n))continue;
                }
                auto hit=surface::firstSegmentHit(view.wall,a,b);
                // Blending nearby solid normals can move the nominal
                // intercept slightly inside. Discard the outbound hit,
                // then keep checking for another wall on this ray.
                if(solidGhost && hit.triangle>=0 && view.wall.normals) {
                    const auto& m=view.wall.normals[hit.triangle].v;
                    if(n.x*m[0]+n.y*m[1]+n.z*m[2]>0)
                        hit=surface::firstSegmentHit(view.wall,a,b,hit.t);
                }
                if(hit.triangle>=0) first=fmin(first,tol+(1-tol)*hit.t);
            }
    if(first>1) return 3;
    return int(first*far>r)+int(first*far>r+h);
}
#endif

// Material quadrature and user sites have no precomputed cell record.
// All eight lanes of a point take exactly the same validity branch.
__device__ inline bool visibleSite(Visibility view,Point origin,Point n,double reach,double h) {
#if __has_include(<SurfaceQueries3D.cuh>)
    if(!view.wall.triangleCount) return true;
    int ok=0;
    if(threadIdx.x%8==0 && fabs(dot(n,n)-1)<1.e-8 && fabs(origin.x)<3 &&
       fabs(origin.y)<3 && fabs(origin.z)<3)
        ok=visibleProbes(view,origin,n,reach,h)==3;
    return __shfl_sync(0xffu<<(threadIdx.x%32/8*8),ok,0,8);
#else
    return true;
#endif
}

template<class T>
void checkVisibility(Grid grid,double epsilon,int resolution,double gap,Visibility view,
                     const Boundary<T>* band,T* support,unsigned char* counts);
} // namespace arborflow::three
