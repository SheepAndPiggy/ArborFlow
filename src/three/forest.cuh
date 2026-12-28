#pragma once
#include "basis.cuh"
#include "window.cuh"
#include <AdaptiveLayout3D.hpp>
#if __has_include(<Refinement3D.hpp>)
#include <Refinement3D.hpp>
#endif
#include <DeviceMesh3D.hpp>
#include <stdexcept>
#include <span>

namespace arborflow::three {
struct PeriodicImbalance : std::invalid_argument {
    PeriodicImbalance() : std::invalid_argument("periodic octree faces violate 2:1 balance") {}
};
// Owned layout survives invalidation of the generator's borrowed device view.
class Topology {
public:
    Grid view() const;
    static void check(const mesh3d::DeviceMesh3D& mesh);
    void assign(mesh3d::DeviceMesh3D mesh,bool indexGeometry=false,int maxLevel=0);
    bool same(octree::OcTreeDeviceView tree);
private:
    gpu::DeviceArray<Cell> cells_;
    gpu::DeviceArray<Face> faces_;
    gpu::DeviceArray<std::uint64_t> codes_;
    gpu::DeviceArray<std::uint8_t> levels_,flags_;
    gpu::DeviceArray<int> mortars_;
    int mortarCount_=0;
    gpu::DeviceArray<unsigned> invalid_{3};
    gpu::DeviceArray<int> representatives_,nextTrace_;
    gpu::DeviceArray<std::uint8_t> selection_;
    int locations_=0;
    unsigned unitLevel_=0, roots_=0, spanRoots_=0;
};

template<class T> struct Boundary;
class Forest {
public:
    explicit Forest(GridOptions options);
    // The supplied frame is device-resident. It determines the refinement
    // surface only. The solver uses the analytic distance, not facet normals.
    void update(const Frame* frame);
    // Spatially ordered, device-resident refinement triangles. Borrowed
    // for this update only. The wall callback defines physical geometry.
    void update(std::span<const surface::TriangleD> triangles);
    void update(surface::LbvhView surface,const Frame* periodic=nullptr);
    void roots();
    void protectWall(double radius);
    template<class T>
    bool refineWake(Grid old,const Vec<T>* u,const Boundary<T>* band,double tolerance);
#if __has_include(<Refinement3D.hpp>)
    template<class T>
    void queueWake(Grid old,const Vec<T>* u,const Boundary<T>* band,double tolerance);
#endif
    octree::OcTreeDeviceView leaves() { return window_.world(tree_.deviceView()); }
    mesh3d::DeviceMesh3D mesh();
private:
    void balanceSeams();
    GridOptions options_;
    octree::OcTreeData tree_;
    octree::AdaptiveLayout3D adaptive_;
#if __has_include(<Refinement3D.hpp>)
    octree::Refinement3D requests_;
    bool wakeQueued_=false,protecting_=false;
#endif
    PeriodicWindow window_;
    gpu::DeviceArray<unsigned> neighbors_;
    gpu::DeviceArray<unsigned> marks_;
    gpu::DeviceArray<std::uint8_t> targets_;
    gpu::DeviceArray<surface::TriangleD> triangles_;
    gpu::DeviceArray<surface::BoxF> boxes_;
    gpu::DeviceArray<int> left_,right_,parents_,arrivals_;
    int divisions_;
};

struct ControlState { Dual angle, speed, bend, bendSpeed; double jump; };
void setFrame(Body body, const int* step, double dt, Frame* frame,
              const ControlState* control=nullptr);
} // namespace arborflow::three
