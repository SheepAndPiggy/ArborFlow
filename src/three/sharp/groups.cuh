#pragma once
#include "rings.cuh"

namespace arborflow::three::sharp {

// All pieces of a group share a polynomial in physical coordinates.
// A member of a group is never discarded, even if it has tiny measure.
template<class T> struct Group {
    int first,count,root;
    int wall; // -1 lower, +1 upper, 0 no plate in its boundary
    T volume;
    Vec<T> centre;
};

template<class T> struct Partition {
    Mesh<T> mesh;
    const int *group,*member; // piece -> group, sorted row -> piece
    const Group<T>* groups;
    int count;
    int rounds;
    __device__ int other(int c,int signedId) const {
        const auto& f=mesh.faces[abs(signedId)-1];
        int peer=signedId>0 ? f.right:f.left;
        if(peer<0)return -1;
        if(f.shift.x || f.shift.y || f.shift.z)return group[peer];
        return group[peer]==c ? -2:group[peer];
    }
};

template<class T> class Aggregates {
public:
    // Slab and tree must match the supplied mesh; the latter remains
    // borrowed by the result. Threshold is relative to a full support
    // volume in this layer, not to the volume of an uncut leaf alone.
    Partition<T> build(octree::OcTreeDeviceView tree,Slab<T> slab,Mesh<T> mesh,
                       double threshold=.2,int maxRings=4);
    Partition<T> build(octree::OcTreeDeviceView tree,Rings<T> rings,Mesh<T> mesh,
                       double threshold=.2,int maxRings=4);
private:
    Partition<T> aggregate(octree::OcTreeDeviceView,Vec<T>,const T*,Mesh<T>,double,int);
    gpu::DeviceArray<Group<T>> groups_;
    gpu::DeviceArray<int> group_,member_,label_,next_,root_,prefix_,sorted_,id_,counts_;
    gpu::DeviceArray<std::byte> scratch_;
};

} // namespace arborflow::three::sharp
