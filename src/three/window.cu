#include "window.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <bit>

namespace arborflow::three {
namespace {
using Tree=octree::OcTreeDeviceView;

__global__ void translate(surface::LbvhView src,const Frame* frame,int roots,RootShift* offset,
                          surface::TriangleD* triangles,surface::BoxF* boxes) {
    int i=blockIdx.x*threads+threadIdx.x;
    if(i>=2*src.triangleCount-1) return;
    auto shift=RootShift::centered(*frame,roots);
    if(i==0) *offset=shift;
    for(int a=0;a<3;a++) {
        double delta=double(shift.offset[a])/roots;
        // Keep the original LBVH hierarchy. The float bounds must
        // still enclose every translated double-precision triangle.
        boxes[i].lo[a]=__double2float_rd(double(src.boxes[i].lo[a])-delta);
        boxes[i].hi[a]=__double2float_ru(double(src.boxes[i].hi[a])-delta);
        if(i<src.triangleCount) for(int j=0;j<3;j++)
            triangles[i].v[j][a]=src.triangles[i].v[j][a]-delta;
    }
}

__global__ void roll(Tree tree,const RootShift* shift,std::uint64_t* keys,std::uint16_t* tags) {
    unsigned i=blockIdx.x*threads+threadIdx.x;
    if(i>=tree.count) return;
    keys[i]=shift->map(tree.codes[i],tree.grid,1);
    tags[i]=tree.levels[i] | (unsigned(tree.flags[i])<<8);
}
__global__ void unpack(unsigned count,const std::uint16_t* tags,std::uint8_t* levels,std::uint8_t* flags) {
    unsigned i=blockIdx.x*threads+threadIdx.x;
    if(i>=count) return;
    levels[i]=tags[i]&255;
    flags[i]=tags[i]>>8;
}
}

surface::LbvhView PeriodicWindow::center(surface::LbvhView source,const Frame* frame,int roots) {
    offset_.resizeDiscard(1);
    triangles_.resizeDiscard(source.triangleCount);
    boxes_.resizeDiscard(2*source.triangleCount-1);
    translate<<<blocks(int(boxes_.size())),threads>>>(source,frame,roots,offset_.data(),
                                                      triangles_.data(),boxes_.data());
    gpu::check(cudaGetLastError(),"center periodic refinement surface");
    active_=true;
    ready_=false;
    source.boxes=boxes_.data();
    source.triangles=triangles_.data();
    return source;
}

Tree PeriodicWindow::world(Tree local) {
    if(!active_) return local;
    if(!ready_) {
        if(local.count>unsigned(INT_MAX/81) || !local.flags || local.zones)
            throw std::invalid_argument("expected an unclassified IBM tree within DG capacity");
        int n=local.count;
        keys_.resizeDiscard(n);
        codes_.resizeDiscard(n);
        tags_.resizeDiscard(n);
        sorted_.resizeDiscard(n);
        levels_.resizeDiscard(n);
        flags_.resizeDiscard(n);
        roll<<<blocks(n),threads>>>(local,offset_.data(),keys_.data(),tags_.data());
        // Stable sorting by just the root bits preserves each subtree.
        int first=3*(int(local.grid.unitLevel)-1);
        int last=first+3*int(std::bit_width(local.grid.rootCount[0]-1));
        auto sort=[&](void* workspace,size_t& bytes) {
            gpu::check(cub::DeviceRadixSort::SortPairs(workspace,bytes,keys_.data(),codes_.data(),
                tags_.data(),sorted_.data(),n,first,last),"sort periodic root codes");
        };
        size_t bytes=0;
        sort(nullptr,bytes);
        scratch_.resizeDiscard(bytes);
        sort(scratch_.data(),bytes);
        unpack<<<blocks(n),threads>>>(n,sorted_.data(),levels_.data(),flags_.data());
        gpu::check(cudaGetLastError(),"restore world refinement flags");
        ready_=true;
    }
    local.codes=codes_.data();
    local.levels=levels_.data();
    local.flags=flags_.data();
    return local;
}
} // namespace arborflow::three
