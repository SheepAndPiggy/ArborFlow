#include "visibility.cuh"
#include "basis.cuh"

namespace arborflow::three {
#if __has_include(<SurfaceQueries3D.cuh>)
namespace {
template<class T>
__global__ void scan(Grid g,double eps,double h,double r,Visibility view,
                     const Boundary<T>* band,unsigned char* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.locations) return;
    int k=g.representative(i);
    auto& b=band[k];
    double d=value(b.distance);
    if(d>=2*eps || (d<=-eps && value(b.extension)==0)) {
        counts[i]=0;
        return;
    }
    Point n=value(b.normal);
    auto foot=g.cells[k/27].node(k%27)-n*(d+view.halfWidth);
    counts[i]=visibleProbes(view,foot,n,r,h,d<0 && view.halfWidth==0);
}

// A Q2 polynomial can contribute up to h/2 outside its leaf. Throughout
// that enlarged box the distance to the nearest GLL node is bounded by
// sqrt(3)*max(h/2,cell.h/4). Only unresolved boxes need a geometric test.
template<class T>
__global__ void donors(Grid g,double h,Visibility view,const Boundary<T>* b,T* support) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count || value(support[c])==0) return;
    auto cell=g.cells[c];
    double radius=sqrt(3.)*fmax(.5*h,.25*cell.h);
    double d=value(b[nodes*c].distance);
    for(int j=1;j<nodes;j++) d=fmin(d,value(b[nodes*c+j].distance));
    if(d+view.halfWidth>radius) return;
    Point delta{.5*h,.5*h,.5*h},size{cell.h,cell.h,cell.h};
    auto lo=cell.lo-delta,hi=cell.lo+size+delta;
    auto images=ImageRange(view.wall.boxes[0],lo,hi);
    for(int i=images.lo[0];i<=images.hi[0];i++)
        for(int j=images.lo[1];j<=images.hi[1];j++)
            for(int k=images.lo[2];k<=images.hi[2];k++) {
                surface::BoxD box{{lo.x+i,lo.y+j,lo.z+k},{hi.x+i,hi.y+j,hi.z+k}};
                if(surface::boxIntersectsSurface(view.wall,box)) {
                    support[c]=0;
                    return;
                }
            }
}
}
#endif
template<class T>
void checkVisibility(Grid g,double eps,int resolution,double gap,Visibility view,
                     const Boundary<T>* b,T* support,unsigned char* counts) {
#if __has_include(<SurfaceQueries3D.cuh>)
    double h=1./resolution;
    donors<<<blocks(g.count),threads>>>(g,h,view,b,support);
    scan<<<blocks(g.locations),threads>>>(g,eps,h,eps+gap*h+view.halfWidth,view,b,counts);
    gpu::check(cudaGetLastError(),"wall visibility");
#endif
}
#define INSTANTIATE(T) \
template void checkVisibility(Grid,double,int,double,Visibility,const Boundary<T>*,T*,unsigned char*);
INSTANTIATE(double)
INSTANTIATE(Dual)
#undef INSTANTIATE
} // namespace arborflow::three
