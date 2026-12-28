#pragma once
#include "schur.cuh"
#include "bpx.cuh"
#include <arborflow/three/solver.cuh>

namespace arborflow::three {
struct Sources;
enum class Stage { Independent, Predictor, Corrector };
class Projection {
public:
    explicit Projection(PressureOptions options={});
    // Coefficients live at all 27 nodes and stay valid through project().
    void prepare(Grid grid,const double* w,const double* dw=nullptr,bool newGrid=true,
                 const Sources* map=nullptr);
    template<class T> void project(Vec<T>* u,Stage stage=Stage::Independent);
    const Pressure* impulse() const { return q_.data(); }
    const Pressure* derivative() const { return dq_.data(); }
    const SolveStats* stats() const { return stats_.data(); }
    size_t matrixBytes() const { return matrix_.matrixBytes(); }
    size_t ownerBytes() const { return matrix_.ownerBytes(); }
    void clearStats() { stats_.fillBytes(0); }
private:
    PressureOptions options_;
    Schur matrix_;
    Hierarchy hierarchy_;
    int capacity_,compactCapacity_;
    const double *weight_=nullptr,*direction_=nullptr;
    gpu::DeviceArray<Pressure> q_,dq_,r_,p_,ap_;
    gpu::DeviceArray<double> sums_;
    gpu::DeviceArray<Pressure> history_[2],resizedHistory_;
    int previous_=0, head_=0;
    gpu::DeviceArray<SolveStats> stats_{1};
};
} // namespace arborflow::three
