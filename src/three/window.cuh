#pragma once
#include "basis.cuh"
#include <OcTreeData.hpp>

namespace arborflow::three {
// The refinement frame differs from the physical frame by complete
// root cells. Neither the leaf width nor its in-root coordinates change.
struct RootShift {
    int offset[3];

    __device__ static RootShift centered(const Frame& pose,int roots) {
        RootShift s;
        for(int i=0;i<3;i++)
            s.offset[i]=__double2int_rd((pose.center[i].v-.5)*roots+.5);
        return s;
    }

    __device__ std::uint64_t map(std::uint64_t key,const octree::GridGeometry& grid,int sign) const {
        unsigned u[3];
        morton::decode(key,u[0],u[1],u[2]);
        int width=1<<(grid.unitLevel-1);
        for(int a=0;a<3;a++) {
            int n=grid.unitCount[a];
            int p=int(u[a])+sign*offset[a]*width;
            u[a]=p<0 ? p+n : p>=n ? p-n : p;
        }
        return morton::encode(u[0],u[1],u[2]);
    }
};

// The local tree remains owned by AdaptiveLayout3D. Reorder only the
// borrowed world view, once per requested layout, entirely on device.
class PeriodicWindow {
public:
    surface::LbvhView center(surface::LbvhView source,const Frame* frame,int roots);
    octree::OcTreeDeviceView world(octree::OcTreeDeviceView local);
    const RootShift* shift() const { return active_ ? offset_.data() : nullptr; }
    void invalidate() { ready_=false; }
    void clear() { active_=ready_=false; }
private:
    bool active_=false,ready_=false;
    gpu::DeviceArray<RootShift> offset_;
    gpu::DeviceArray<surface::TriangleD> triangles_;
    gpu::DeviceArray<surface::BoxF> boxes_;
    gpu::DeviceArray<std::uint64_t> keys_,codes_;
    gpu::DeviceArray<std::uint16_t> tags_,sorted_;
    gpu::DeviceArray<std::uint8_t> levels_,flags_,scratch_;
};
} // namespace arborflow::three
