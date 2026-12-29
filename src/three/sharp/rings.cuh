#pragma once
#include "slab.cuh"

namespace arborflow::three::sharp {

// Annular fluid between concentric cylinders. Artificial radii create
// radial DG layers, not additional physical walls. The periodic axis
// may be any one of the three coordinate axes of the octree.
template<class T> struct Rings {
    Vec<T> centre;
    int axis;
    const T* radius;
    int layers;
    __device__ int u() const {return (axis+1)%3;}
    __device__ int v() const {return (axis+2)%3;}
};

template<class T> class RingMesh {
public:
    Mesh<T> build(octree::OcTreeDeviceView tree,mesh3d::FacePatchView3D table,Rings<T> rings);
    std::size_t pointCount() const {return points_.size();}
private:
    gpu::DeviceArray<int> first_,count_,start_,tiles_,offsets_,status_;
    gpu::DeviceArray<std::byte> temp_;
    gpu::DeviceArray<Piece<T>> cells_;
    gpu::DeviceArray<Facet<T>> faces_;
    gpu::DeviceArray<SurfacePoint<T>> points_;
};

} // namespace arborflow::three::sharp
