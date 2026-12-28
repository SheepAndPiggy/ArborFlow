#include "mixed.cuh"
#include "warp.cuh"

namespace arborflow::three {
namespace {
// Materialize only the coarse endpoint values requiring all four traces.
// Different faces of one leaf write disjoint scalar components.
template<class T>
__global__ void coarseFlux(Grid g,const Vec<T>* u,Vec<T>* flux) {
    int m=blockIdx.x*blockDim.x+threadIdx.x;
    if(m>=g.mortarCount) return;
    int key=g.mortars[m],c=key/6,axis=(key%6)/2,side=key%2;
    auto trace=normalTrace(g,u,c,axis,side);
    for(int j=0;j<3;j++) for(int i=0;i<3;i++)
        flux[27*c+node(axis,2*side,i,j)][axis]=trace.eval(i-1,j-1);
}
template<class T>
__global__ void fluxKernel(Grid grid,const Vec<T>* u,Vec<T>* flux) {
    int c=warpCell(),l=cellLane();
    if(c>=grid.count || l>=nodes) return;
    int k=27*c+l;
    Vec<T> out;
    for(int a=0;a<3;a++) {
        int i=coordinate(l,a),origin=l-i*stride(a);
        T x=u[k][a], face=x;
        if(i!=1) {
            const auto& f=grid.face(c,2*a+i/2);
            if(f.piece<0) face=0.5*(x+u[27*f.neighbor[0]+origin+(2-i)*stride(a)][a]);
            else if(f.piece==4) face=flux[k][a];
        }
        T lo=exchange(x-face,origin),hi=exchange(x-face,origin+2*stride(a));
        T v=i==1 ? x+0.25*(lo+hi) : face;
        // The 1-D L2 projection onto P1 is exact for quadratic data.
        for(int t=0;t<2;t++) {
            int d=tangential(a,t),j=coordinate(l,d);
            int first=l-j*stride(d);
            T left=exchange(v,first),mid=exchange(v,first+stride(d));
            T right=exchange(v,first+2*stride(d));
            v=(left+4*mid+right)/6+(right-left)*(0.5*(j-1));
        }
        out[a]=v;
    }
    flux[k]=out;
}
__global__ void forward(Grid grid,const Pressure* p,const double* w,Point* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<nodes*grid.count) u[k]=gradient(grid,p,k/nodes,k%nodes)*w[k];
}
__global__ void transpose(Grid grid,const Point* u,Pressure* b) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<grid.count) b[c]=divergence(grid,u,c);
}
}
template<class T>
void reconstructFlux(Grid grid,const Vec<T>* velocity, Vec<T>* flux) {
    if(grid.mortarCount) coarseFlux<<<blocks(grid.mortarCount),threads>>>(grid,velocity,flux);
    fluxKernel<<<cellBlocks(grid.count),threads>>>(grid,velocity,flux);
    gpu::check(cudaGetLastError(),"octree RT1 flux");
}
template void reconstructFlux(Grid,const Point*,Point*);
template void reconstructFlux(Grid,const Tangent*,Tangent*);

void applyMixed(Grid grid,const Pressure* p,const double* w,Point* u,Pressure* b) {
    forward<<<blocks(nodes*grid.count),threads>>>(grid,p,w,u);
    transpose<<<blocks(grid.count),threads>>>(grid,u,b);
    gpu::check(cudaGetLastError(),"separate G and B");
}
} // namespace arborflow::three
