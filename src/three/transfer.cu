#include "transfer.cuh"
#include <OctreeNeighbors.cuh>
#include <stdexcept>

namespace diffibm::three {
namespace {
__global__ void ranges(Grid old, Grid next, Sources* map) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=next.count) return;
    auto code=next.codes[c];
    int i=octree::findLeaf(old.codes,old.count,code);
    int j=i;
    if(old.levels[i]>next.levels[c]) {
        int bits=3*(next.unitLevel-next.levels[c]);
        j=octree::findLeaf(old.codes,old.count,code|((1ull<<bits)-1));
    }
    map[c]={i,j+1};
}

// Reproducing kernel of P2 on [0,1], evaluated at parent node i.
// Integrate its restriction against the child's nodal basis with exact
// (not lumped) mass. This also covers several levels collapsed at once.
__device__ double dualBasis(int i, double s) {
    double a=i-1, b=2*s-1;
    return 1+3*a*b+1.25*(3*a*a-1)*(3*b*b-1);
}
__device__ void projection(double* row, int i, double shift, double ratio) {
    double a=dualBasis(i,shift), b=dualBasis(i,shift+0.5*ratio), c=dualBasis(i,shift+ratio);
    row[0]=ratio*(4*a+2*b-c)/30;
    row[1]=ratio*(2*a+16*b+2*c)/30;
    row[2]=ratio*(-a+2*b+4*c)/30;
}
template<class T>
__global__ void change(Grid old, Grid next, const Sources* map, const Vec<T>* src, Vec<T>* dst) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*next.count) return;
    int c=k/nodes, l=k%nodes;
    Sources region=map[c];
    Cell target=next.cells[c];
    if(old.levels[region.begin]==next.levels[c]) {
        dst[k]=src[nodes*region.begin+l];
        return;
    }
    Vec<T> result{};
    for(int j=region.begin;j<region.end;j++) {
        Cell source=old.cells[j];
        double m[3][3];
        for(int a=0;a<3;a++) {
            int i=coordinate(l,a);
            if(target.h<source.h) {
                double s=(target.lo[a]-source.lo[a]+0.5*i*target.h)/source.h;
                for(int t=0;t<3;t++) m[a][t]=basis(t,s);
            } else {
                projection(m[a],i,(source.lo[a]-target.lo[a])/target.h,source.h/target.h);
            }
        }
        for(int z=0;z<3;z++) {
            Vec<T> layer{};
            for(int y=0;y<3;y++) {
                Vec<T> line{};
                for(int x=0;x<3;x++) line=line+src[nodes*j+9*z+3*y+x]*m[0][x];
                layer=layer+line*m[1][y];
            }
            result=result+layer*m[2][z];
        }
    }
    dst[k]=result;
}
}
void mapSources(Grid old, Grid next, Sources* map) {
    if(!old.count || !next.count || old.unitLevel!=next.unitLevel || old.roots!=next.roots)
        throw std::invalid_argument("incompatible adaptive DG layouts");
    ranges<<<blocks(next.count),threads>>>(old,next,map);
    gpu::check(cudaGetLastError(),"Morton transfer ranges");
}
template<class T>
void transfer(Grid old, Grid next, const Sources* map, const Vec<T>* src, Vec<T>* dst) {
    if(src==dst) throw std::invalid_argument("adaptive DG transfer requires distinct buffers");
    change<<<blocks(nodes*next.count),threads>>>(old,next,map,src,dst);
    gpu::check(cudaGetLastError(),"conservative Q2 octree transfer");
}
template void transfer(Grid,Grid,const Sources*,const Point*,Point*);
template void transfer(Grid,Grid,const Sources*,const Tangent*,Tangent*);
} // namespace diffibm::three
