#pragma once
#include "ring_clip.cuh"
#include "plate.cuh"
#include <LeafMap3D.hpp>

namespace arborflow::three::sharp {
using Offset=unsigned long long;

// All input device views, including cut coordinates, stay alive until the
// overlay is no longer used. Use slab for planes, rings for closed
// cylinders. The mesh axis identifies the geometry.
template<class T> struct Region {
    octree::OcTreeDeviceView tree;
    Slab<T> slab{};
    Mesh<T> fluid;
    Rings<T> rings{};
    Plate<T> plate{};
};
template<class T> struct Bounds {
    Vec<T> lo,hi;
};
template<class T> struct Intersection {
    Bounds<T> box;
    T lower,upper;
    Vec<T> shift; // includes any periodic image: old point + shift = new point
    int source,target;
    // Fill the aligned trailing slot even on a complete record download.
    std::int64_t strip=-1; // -1 without a chord cut; 0,1,2 as on the plate
    // The common box and layer limits can use a local origin along
    // the normal. The material shift itself stays in world coordinates.
    T normalOrigin{};
};
template<class T> struct Overlay {
    Region<T> old,current;
    const Intersection<T>* pairs;
    const Offset* start; // target piece -> range of pairs
    int count;
    bool contact; // change of a clipping or transport active set
    // For a common circular section only, pair -> integration tiles.
    const Offset* tileStart=nullptr;
    const radial::Tile<T>* tiles=nullptr;
};

// Conservative transfer requires both source and destination coverage.
// This builder only computes the common volume; coverage is checked
// separately, so a partial overlap cannot silently become a remap.
template<class T> class Overlaps {
public:
    Overlay<T> build(Region<T> old,Region<T> current,Vec<T> shift);
    Overlay<T> buildDevice(Region<T> old,Region<T> current,const Vec<T>* shift);
private:
    Overlay<T> make(Region<T>,Region<T>,Vec<T>,const Vec<T>*);
    mesh3d::LeafMap3D leafMap_;
    gpu::DeviceArray<Offset> counts_,start_,tileStart_;
    gpu::DeviceArray<int> status_;
    gpu::DeviceArray<std::byte> temp_;
    gpu::DeviceArray<Intersection<T>> pairs_;
    gpu::DeviceArray<radial::Tile<T>> tiles_;
};

} // namespace arborflow::three::sharp
