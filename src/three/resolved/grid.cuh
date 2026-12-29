#pragma once
#include "three/basis.cuh"
#include <cstddef>

namespace arborflow::three::resolved {

// Half-height is one. X/Z are periodic. Each half has core+band
// octree roots along Y. The first band roots next to the plate are
// split once, then each fine leaf gets 'pieces' independent DG elements.
struct Layout {
    int nx=12,nz=10,core=5,band=3,pieces=2;
    double ratio=1.18,lx=2*pi,lz=pi;
    bool cubicNormal=false; // only in elements touching the plates
    __host__ __device__ int fineLayers() const { return 2*band*pieces; }
    __host__ __device__ int layers() const { return 2*(fineLayers()+core); }
    __host__ __device__ int plane() const { return nx*nz; }
    __host__ __device__ int wallNodes() const { return 2*4*plane()*9; }
    __host__ __device__ int split() const { return 8*fineLayers()*plane(); }
    __host__ __device__ int count() const { return split()+2*core*plane(); }
    __host__ __device__ int leaves() const { return split()/pieces+2*core*plane(); }
    __host__ __device__ double outerHeight() const { return 1./(band+core); }
    void validate() const;
};

// Layers on both halves run from their outside endpoint (plate or
// symmetry plane) to the interface. Local physical axes never reverse.
struct Layer {
    int first,nx,nz,wall;  // wall=-1 lower, +1 upper, zero otherwise
    double lo;
    Point h,inv;
    double volume,filter;
    __host__ __device__ bool fixed(int k) const {
        return wall && k/3%3==wall+1;
    }
    __host__ __device__ Point point(int c,int k) const {
        return {((c-first)%nx+.5*(k%3))*h.x,lo+.5*(k/3%3)*h.y,
                ((c-first)/nx+.5*(k/9))*h.z};
    }
};

constexpr int plate=5; // no neighbor, normal trace equal to constrained value
struct Mesh {
    Layout layout;
    // Connectivity only. Never use cubic metrics on a stretched element.
    Grid links;
    const Layer* layers;
    __host__ __device__ int layerIndex(int c) const {
        int plane=layout.plane();
        return c<layout.split() ? c/(4*plane) : 2*layout.fineLayers()+(c-layout.split())/plane;
    }
    __host__ __device__ const Layer& layer(int c) const { return layers[layerIndex(c)]; }
};

// Owns the packed, fixed device topology independent of ArborMesh updates.
class ChannelGrid {
public:
    explicit ChannelGrid(Layout layout);
    Mesh view() const;
private:
    Layout layout_;
    gpu::DeviceArray<Face> faces_;
    gpu::DeviceArray<int> mortars_;
    gpu::DeviceArray<Layer> layers_;
};

} // namespace arborflow::three::resolved
