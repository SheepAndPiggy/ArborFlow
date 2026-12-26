#include "mixed.cuh"

namespace diffibm::three {
namespace {
template<class T>
__global__ void fluxKernel(Grid grid, const Vec<T>* u, Vec<T>* flux) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=9*grid.count) return;
    int c=k/9, axis=k%3, l=k/3%3;
    Trace<T> line;
    if(l!=1) line=normalTrace(grid,u,c,axis,l/2);
    else {
        auto lo=normalTrace(grid,u,c,axis,0), hi=normalTrace(grid,u,c,axis,1);
        auto mean=meanTrace(u,c,axis);
        for(int m=0;m<4;m++) line.v[m]=(6*mean.v[m]-lo.v[m]-hi.v[m])*0.25;
    }
    for(int j=0;j<3;j++) for(int i=0;i<3;i++)
        flux[nodes*c+node(axis,l,i,j)][axis]=line.eval(i-1,j-1);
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
    fluxKernel<<<blocks(9*grid.count),threads>>>(grid,velocity,flux);
    gpu::check(cudaGetLastError(),"octree RT1 flux");
}
template void reconstructFlux(Grid,const Point*,Point*);
template void reconstructFlux(Grid,const Tangent*,Tangent*);

void applyMixed(Grid grid,const Pressure* p,const double* w,Point* u,Pressure* b) {
    forward<<<blocks(nodes*grid.count),threads>>>(grid,p,w,u);
    transpose<<<blocks(grid.count),threads>>>(grid,u,b);
    gpu::check(cudaGetLastError(),"separate G and B");
}
} // namespace diffibm::three
