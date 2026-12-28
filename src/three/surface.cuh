#pragma once
#include "forest.cuh"
#include "bend.cuh"
#include <arborflow/three/solver.cuh>
#include <optional>

namespace arborflow::three {
struct FacetMesh {
    int count;
    const mesh::Triangle* triangles;
    const mesh::Vec3d* reference;
    const Tangent* vertices;
    bool membrane;
    size_t vertexCount=0;
};
// The reference connectivity and sorted IDs do not change. The generator
// and BDIM see the same coordinates, indexed in the original vertex order.
class MovingSurface {
public:
    MovingSurface(const Options& options,const mesh::Geometry& reference,
                  std::span<const double> spanMode={},SurfaceDesign design={});
    void pose(const Frame* frame,bool adapt);
    octree::OcTreeDeviceView leaves() const { return generator_.value().deviceView(); }
    mesh3d::DeviceMesh3D mesh() const { return generator_.value().deviceMesh(); }
    template<class T>
    void measure(Grid g,const Frame* frame,double eps,Boundary<T>* band);
    const mesh::Vec3d* vertices() const { return posed_.data(); }
    bool hasMode() const { return !sectionZ_.empty(); }
    size_t vertexCount() const { return posed_.size(); }
    const Dual* referenceMoments() const { return moments_.data(); }
    surface::LbvhView bvh() const;
    FacetMesh facets() const {
        return {int(topology_.size()),topology_.data(),initial_.data(),differentiated_.data(),
                membrane_,initial_.size()};
    }
    SpanMode mode() const { return {sectionZ_.data(),shape_.data(),int(sectionZ_.size())}; }
private:
    gpu::DeviceArray<double> sectionZ_,shape_;
    Point pivot_;
    double margin_;
    int periodicRoots_=0;
    double reach_=0;
    bool membrane_,smoothSolid_;
    gpu::DeviceArray<int> triangleHints_;
    int hintCount_=0;
    gpu::DeviceArray<unsigned> invalid_{1};
    gpu::DeviceArray<Dual> moments_{5}; // volume, first moments and integrated mode
    std::optional<octree::AdaptiveMotion3D> generator_;
    surface::SurfaceData reference_;
    // Generator storage is valid only until the next pose or grid update.
    surface::LbvhView borrowed_{};
    const int* borrowedParents_=nullptr;
    bool checkedOrder_=false,sharedOrder_=false;
    gpu::DeviceArray<mesh::Vec3d> initial_,posed_;
    gpu::DeviceArray<Point> direction_;
    gpu::DeviceArray<surface::TriangleD> referenceSheet_;
    gpu::DeviceArray<Tangent> differentiated_;
    gpu::DeviceArray<mesh::Triangle> topology_;
    gpu::DeviceArray<surface::TriangleD> triangles_;
    gpu::DeviceArray<surface::BoxF> boxes_;
    gpu::DeviceArray<int> parents_,arrivals_,neighbor_;
    gpu::DeviceArray<Point> vertexNormal_;
    gpu::DeviceArray<surface::NormalD> normals_;
    gpu::DeviceArray<surface::PseudoNormalsD> pseudo_;
};
} // namespace arborflow::three
