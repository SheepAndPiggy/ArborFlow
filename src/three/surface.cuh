#pragma once
#include "forest.cuh"
#include "bend.cuh"
#include <diffibm/three/solver.cuh>

namespace diffibm::three {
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
    MovingSurface(const Options& options,const mesh::Geometry& reference,std::span<const double> spanMode={});
    void pose(const Frame* frame,bool adapt);
    octree::OcTreeDeviceView leaves() const { return generator_.deviceView(); }
    mesh3d::DeviceMesh3D mesh() const { return generator_.deviceMesh(); }
    template<class T>
    void measure(Grid g,const Frame* frame,double eps,Boundary<T>* band) const;
    const mesh::Vec3d* vertices() const { return posed_.data(); }
    bool hasMode() const { return !sectionZ_.empty(); }
    size_t vertexCount() const { return posed_.size(); }
    const double* referenceMoments() const { return moments_.data(); }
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
    bool membrane_;
    gpu::DeviceArray<unsigned> invalid_{1};
    gpu::DeviceArray<double> moments_{5}; // volume, first moments and integrated mode
    octree::AdaptiveMotion3D generator_;
    surface::SurfaceData reference_;
    gpu::DeviceArray<mesh::Vec3d> initial_,posed_;
    gpu::DeviceArray<Tangent> differentiated_;
    gpu::DeviceArray<mesh::Triangle> topology_;
    gpu::DeviceArray<surface::TriangleD> triangles_;
    gpu::DeviceArray<surface::BoxF> boxes_;
    gpu::DeviceArray<int> parents_,arrivals_,neighbor_;
    gpu::DeviceArray<Point> vertexNormal_;
    gpu::DeviceArray<surface::NormalD> normals_;
    gpu::DeviceArray<surface::PseudoNormalsD> pseudo_;
};
} // namespace diffibm::three
