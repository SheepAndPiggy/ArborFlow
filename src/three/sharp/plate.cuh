#pragma once
#include "slab.cuh"

namespace arborflow::three::sharp {

// At n.X = slab.cut[plane], close only begin <= tangent.X <= end.
// The fluid extends around the tips. The remaining tangent direction
// reaches the box or a periodic seam. All coordinates are world lengths.
template<class T> struct Plate {
    int plane;
    Vec<T> tangent;
    T begin,end;
    __device__ bool adjacent(int layer) const {return layer==plane-1 || layer==plane;}
};

template<class T> class PlateMesh {
public:
    // The two end cuts of the stack must enclose the complete box.
    // The returned mesh borrows storage until the next build.
    Mesh<T> build(octree::OcTreeDeviceView tree,mesh3d::FacePatchView3D patches,
                  Slab<T> layers,Plate<T> plate);
private:
    SlabMesh<T> base_;
    gpu::DeviceArray<Piece<T>> cells_;
    gpu::DeviceArray<Facet<T>> faces_;
    gpu::DeviceArray<int> first_,size_,start_,leafStart_,status_;
    gpu::DeviceArray<std::byte> scratch_;
};
} // namespace arborflow::three::sharp
