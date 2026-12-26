#pragma once
#include "mixed.cuh"

namespace diffibm::three {
// Continuous trilinear auxiliary spaces on the nested octree. A vertex is
// present at a given depth only when all eight incident octants exist there.
struct Patch {
    int child[8], incident[8], vertex[8];
    int parent, octant, first, depth;
};
constexpr int depths=22;
struct Ranges {
    int begin[depths], end[depths], count, levels;
};
struct Multilevel {
    const Patch* nodes;
    const Ranges* levels;
    const double* scale;
    Pressure* restricted;
    Pressure* prolonged;
    double* correction;
};
class Hierarchy {
public:
    void build(Grid grid);
    void weights(Grid grid,const double* w);
    Multilevel view() {
        return {nodes_.data(),levels_.data(),scale_.data(),restricted_.data(),
                prolonged_.data(),correction_.data()};
    }
private:
    int span_=0;
    gpu::DeviceArray<Patch> nodes_;
    gpu::DeviceArray<Ranges> levels_{1};
    gpu::DeviceArray<int> slots_,counts_{depths};
    gpu::DeviceArray<double> scale_,averages_,correction_;
    gpu::DeviceArray<Pressure> restricted_,prolonged_;
};

// A vertex basis (1+-xi)(1+-eta)(1+-zeta)/8 expressed in pressure modes.
__host__ __device__ constexpr double vertexBasis(int corner,int mode) {
    double x=0.125;
    for(int d=0;d<3;d++) if(mode&(1<<d)) x*=(corner&(1<<d)) ? 1/rt3 : -1/rt3;
    return x;
}
// Parent trilinear vertex shape at local corner v in child q. Each
// coordinate is exactly 0, 1/2 or 1.
__host__ __device__ constexpr double parentBasis(int i,int q,int v) {
    int b=q^v;
    if((v^i)&~b) return 0;
    return 1./(1<<((b&1)+((b>>1)&1)+(b>>2)));
}
} // namespace diffibm::three
