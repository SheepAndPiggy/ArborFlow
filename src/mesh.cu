#include "mesh.cuh"
#include <QuadTreeData.hpp>
#include <cmath>

namespace arborflow {
namespace {
__global__ void indexRoots(quadtree::DeviceView tree, int n, int* inverse) {
    unsigned k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k>=tree.count) return;
    unsigned x,y;
    quadtree::decode(tree.codes[k],x,y);
    unsigned span=quadtree::cellUnits(tree.grid,quadtree::kBaseLevel);
    inverse[x/span+n*(y/span)]=k;
}
__global__ void connect(quadtree::DeviceView tree, int n, const int* inverse, Cell* cells) {
    unsigned k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k>=tree.count) return;
    int i=k%n, j=k/n, c=inverse[k];
    auto box=quadtree::cellBox(tree.grid,tree.codes[c],tree.levels[c]);
    cells[c]={box.lo.x,box.lo.y,tree.grid.rootSize.x,
              {inverse[(i+n-1)%n+n*j],inverse[(i+1)%n+n*j],
               inverse[i+n*((j+n-1)%n)],inverse[i+n*((j+1)%n)]}};
}
}
gpu::DeviceArray<Cell> makeGrid(int n, gpu::DeviceArray<int>* map) {
    if(n<3 || n>15000) throw std::invalid_argument("invalid grid resolution");
    double base=std::nextafter(1.0/n,0.0);
    quadtree::QuadTreeData tree({{0,0},{1,1}},{base,base});
    if(tree.leafCount()!=size_t(n)*n) throw std::runtime_error("unexpected ArborMesh root count");
    gpu::DeviceArray<int> inverse(n*n);
    gpu::DeviceArray<Cell> cells(n*n);
    indexRoots<<<blocks(n*n),threads>>>(tree.deviceView(),n,inverse.data());
    connect<<<blocks(n*n),threads>>>(tree.deviceView(),n,inverse.data(),cells.data());
    gpu::check(cudaGetLastError(),"periodic mesh");
    if(map) map->swap(inverse);
    return cells;
}
} // namespace arborflow
