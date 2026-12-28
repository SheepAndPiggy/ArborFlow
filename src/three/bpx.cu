#include "bpx.cuh"
#include <OctreeNeighbors.cuh>

namespace arborflow::three {
namespace {
struct Layout {
    unsigned units,span;
    int up, shift, planar=0;
    __host__ explicit Layout(Grid g) {
        units=g.roots<<(g.unitLevel-1);
        span=g.zRoots()<<(g.unitLevel-1);
        up=0;
        for(unsigned n=g.roots,z=g.zRoots(); n>2 && n%2==0 && (z==1 || z%2==0); n/=2) {
            if(z==1) planar+=(n/2)*(n/2);
            else z/=2;
            ++up;
        }
        shift=int(g.unitLevel)-1+up;
    }
    __device__ int depth(Grid g,int c) const { return g.levels[c]-1+up; }
    __device__ int bits(int d) const { return 3*(shift-d); }
    __device__ std::uint64_t mask(int d) const { return (1ull<<bits(d))-1; }
};
// A parent is emitted exactly once, by the first leaf of its Morton range.
__global__ void countAncestors(Grid g,Layout l,int* counts) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    for(int d=l.depth(g,c)-1;d>=0 && !(g.codes[c]&l.mask(d));d--)
        atomicAdd(counts+d,1);
}
__global__ void prefix(int n,int* counts,Ranges* ranges) {
    int next=n;
    ranges->levels=0;
    for(int d=0;d<depths;d++) {
        int length=counts[d];
        ranges->begin[d]=counts[d]=next;
        next+=length;
        ranges->end[d]=next;
        if(length) ranges->levels=d+1;
    }
    ranges->count=next;
}
__global__ void identify(Grid g,Layout l,int* counts,int* slots,Patch* patches) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    int level=l.depth(g,c);
    for(int d=level;d>=0 && !(g.codes[c]&l.mask(d));d--) {
        int id=d==level ? c : atomicAdd(counts+d,1);
        slots[c*depths+d]=id;
        patches[id].first=c;
        patches[id].depth=d;
    }
}
__global__ void connectivity(Grid g, Layout l, const Ranges* ranges,const int* slots,Patch* nodes) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=ranges->count) return;
    auto& p=nodes[id];
    auto code=g.codes[p.first];
    int d=p.depth;
    unsigned h=1u<<(l.shift-d);
    if(d>0) {
        int c=octree::findLeaf(g.codes,g.count,code&~l.mask(d-1));
        int parent=slots[depths*c+d-1];
        int q=(code>>l.bits(d))&7;
        p.parent=parent;
        p.octant=q;
        nodes[parent].child[q]=id;
        // Once only one periodic cell remains across the span, repeat
        // the same four children. Its two z endpoints coincide.
        if(h>=l.span) nodes[parent].child[q+4]=id;
    }
    unsigned x,y,z;
    morton::decode(code,x,y,z);
    int adjacent[8];
    adjacent[0]=id;
    for(int q=1;q<8;q++) {
        auto key=morton::encode(q&1 ? (x ? x-h : l.units-h) : x,
                                q&2 ? (y ? y-h : l.units-h) : y,
                                q&4 ? (z ? z-h : (h<l.span ? l.span-h : 0)) : z);
        int c=octree::findLeaf(g.codes,g.count,key);
        if(l.depth(g,c)<d) return;
        adjacent[q]=slots[depths*c+d];
    }
    for(int q=0;q<8;q++) {
        p.incident[q]=adjacent[q];
        nodes[adjacent[q]].vertex[q]=id;
    }
}
__global__ void meanWeight(int n,const double* w,double* mean) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=n) return;
    double a=0;
    for(int k=0;k<nodes;k++) a+=mass(k)*w[c*nodes+k];
    mean[c]=a;
}
__global__ void coarsen(int depth, const Patch* patch, const Ranges* levels,double* mean) {
    int k=levels->begin[depth]+blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=levels->end[depth]) return;
    double a=0;
    for(int i=0;i<8;i++) a+=mean[patch[k].child[i]];
    mean[k]=a/8;
}
__global__ void scaling(Layout l,const Patch* patch,const Ranges* levels,
                        const double* mean,double* d) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=levels->count) return;
    d[k]=0;
    if(patch[k].incident[0]<0) return;
    double h=double(1u<<(l.shift-patch[k].depth))/l.units;
    double a=0;
    for(int j=0;j<8;j++) a+=mean[patch[k].incident[j]];
    // Each incident cube contributes h/3 times its mean mobility to
    // the trilinear hat's energy. Local block Jacobi controls DG jumps.
    // Each planar restriction repeats its load twice. Using the
    // virtual height h cancels exactly that factor in the hat scale.
    d[k]=3/(h*a);
}
}
void Hierarchy::build(Grid grid) {
    Layout l(grid);
    int n=grid.count;
    // A full 8-ary forest has at most floor(n/7) internal nodes.
    // Any extra xy levels use four children per parent.
    int total=n+n/7+l.planar;
    span_=l.shift;
    nodes_.resizeDiscard(total);
    nodes_.fillBytes(0xff);
    slots_.resizeDiscard(size_t(n)*depths);
    counts_.fillBytes(0);
    countAncestors<<<blocks(n),threads>>>(grid,l,counts_.data());
    prefix<<<1,1>>>(n,counts_.data(),levels_.data());
    identify<<<blocks(n),threads>>>(grid,l,counts_.data(),slots_.data(),nodes_.data());
    connectivity<<<blocks(total),threads>>>(grid,l,levels_.data(),slots_.data(),nodes_.data());
    gpu::check(cudaGetLastError(),"BPX hierarchy");
    restricted_.resizeDiscard(total);
    prolonged_.resizeDiscard(total);
    averages_.resizeDiscard(total);
    scale_.resizeDiscard(total);
    correction_.resizeDiscard(total);
}
void Hierarchy::weights(Grid g,const double* w) {
    int n=g.count,total=int(nodes_.size());
    meanWeight<<<blocks(n),threads>>>(n,w,averages_.data());
    for(int d=span_-1;d>=0;d--)
        coarsen<<<blocks(total-n+1),threads>>>(d,nodes_.data(),levels_.data(),averages_.data());
    scaling<<<blocks(total),threads>>>(Layout(g),nodes_.data(),levels_.data(),averages_.data(),scale_.data());
    gpu::check(cudaGetLastError(),"BPX scaling");
}
} // namespace arborflow::three
