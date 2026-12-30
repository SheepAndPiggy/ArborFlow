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
    // -1: closed annulus. For an exterior cylinder the last radius
    // encloses the box, and this direction (2*axis+positive) is open.
    int outlet=-1;
    // A translating frame supplies its absolute centre on device. The
    // pointer must outlive the cut mesh and any transfer from this pose.
    const Vec<T>* deviceCentre=nullptr;
    __device__ Vec<T> centreAtCut() const {return deviceCentre?*deviceCentre:centre;}
    __device__ int u() const {return (axis+1)%3;}
    __device__ int v() const {return (axis+2)%3;}
};

template<class T> class RingMesh {
public:
    // Device flags for OcTreeData::splitLeaves. Recheck after balancing,
    // before constructing the public face patch table. Never join
    // disconnected fluid components into one polynomial.
    const std::uint8_t* markDisconnected(octree::OcTreeDeviceView tree,Rings<T> rings);
    Mesh<T> build(octree::OcTreeDeviceView tree,mesh3d::FacePatchView3D table,Rings<T> rings);
    std::size_t pointCount() const {return points_.size();}
private:
    gpu::DeviceArray<int> first_,count_,start_,tiles_,offsets_,status_;
    gpu::DeviceArray<std::uint8_t> split_;
    gpu::DeviceArray<std::byte> temp_;
    gpu::DeviceArray<Piece<T>> cells_;
    gpu::DeviceArray<Facet<T>> faces_;
    gpu::DeviceArray<SurfacePoint<T>> points_;
};

} // namespace arborflow::three::sharp
