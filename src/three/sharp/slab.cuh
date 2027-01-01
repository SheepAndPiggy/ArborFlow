#pragma once
#include "three/basis.cuh"
#include <FacePatches3D.hpp>

namespace arborflow::three::sharp {

// An ordered stack of parallel planes, in physical length units. cut is
// device memory, borrowed until build returns. Fluid is between the two
// outer planes. Interior planes are fluid interfaces, never solid walls.
template<class T> struct Slab {
    Vec<T> normal;
    const T* cut;
    int layers; // cut has layers+1 entries
};

enum class Boundary { Interior, Lower, Upper, Box, Outflow };

// Surface samples are shared by both traces. A flat polygon has no
// stored samples. Curved interfaces carry pointwise unit normals.
template<class T> struct SurfacePoint {
    Vec<T> x,normal;
    T weight;
};

template<class T> struct Polygon {
    // A box section may gain two vertices at the tips of a finite plate.
    static constexpr int capacity=8;
    Vec<T> point[capacity];
    int count;
};

template<class T> struct Facet {
    Polygon<T> polygon;
    Vec<T> normal; // points from left to right; either side may be exterior (-1)
    Vec<T> centre;
    T area;
    Point shift;   // translate right into left's frame
    int left,right;
    Boundary boundary;
    const SurfacePoint<T>* samples;
    int tiles;

    __device__ Vec<T> vertex(int i,bool rightSide) const {
        Vec<T> p=polygon.point[i];
        if(rightSide)for(int j=0;j<3;j++)p[j]=p[j]-shift[j];
        return p;
    }
};

template<class T> struct Piece {
    int leaf,layer;
    // 24 possible background patches, two layer sections and at most
    // two extra chord cuts on each quadrant of a neighbouring layer.
    static constexpr int capacity=34;
    int count,face[capacity]; // signed (id+1), positive for the left incidence
    bool fullLeaf;
    unsigned char strip; // separate aggregation across a plate tip
    double height; // axial extent for extruded cuts
    Vec<T> centre;
    T volume;
};

template<class T> struct Mesh {
    const Piece<T>* cells;
    const Facet<T>* faces;
    int count,faceCount;
    bool contact; // plane on a grid vertex: derivative needs a one-sided check
    const int* leafStart; // fluid-piece range [leafStart[i],leafStart[i+1])
    int axis=-1; // extrusion axis or -1 for plane stacks
    Vec<T> centre{};
    bool open=false;
    const Vec<T>* deviceCentre=nullptr;
    int plate=-1; // internal plane with a finite solid footprint
    __device__ Vec<T> centreAtCut() const {return deviceCentre?*deviceCentre:centre;}
};

template<class T> class SlabMesh {
public:
    // The background and its complete patch table must refer to the same
    // balanced tree. Output is owned until rebuild or destruction.
    Mesh<T> build(octree::OcTreeDeviceView tree,mesh3d::FacePatchView3D patches,Slab<T> slab,
                  bool joinOuterLayers=false);
private:
    gpu::DeviceArray<int> start_,first_,size_,status_;
    gpu::DeviceArray<std::byte> scratch_;
    gpu::DeviceArray<Piece<T>> cells_;
    gpu::DeviceArray<Facet<T>> faces_;
};
} // namespace arborflow::three::sharp
