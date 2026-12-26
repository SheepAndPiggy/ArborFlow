#pragma once
#include "schur.cuh"
#include "bpx.cuh"

namespace diffibm::three {
struct SolveStats {
    int calls, iterations, maximum, failures;
};
struct PressureOptions {
    double tolerance=1e-11;
    int maxIterations=1500;
    double multilevel=0.5;
};
class Projection {
public:
    explicit Projection(PressureOptions options={});
    // Coefficients live at all 27 nodes and stay valid through project().
    void prepare(Grid grid,const double* w,const double* dw=nullptr,bool newGrid=true);
    template<class T> void project(Vec<T>* u);
    const Pressure* impulse() const { return q_.data(); }
    const Pressure* derivative() const { return dq_.data(); }
    const SolveStats* stats() const { return stats_.data(); }
    void clearStats() { stats_.fillBytes(0); }
private:
    PressureOptions options_;
    Schur matrix_;
    Hierarchy hierarchy_;
    int capacity_;
    const double *weight_=nullptr,*direction_=nullptr;
    gpu::DeviceArray<Pressure> q_,dq_,r_,p_,ap_;
    gpu::DeviceArray<double> sums_;
    gpu::DeviceArray<SolveStats> stats_{1};
};
} // namespace diffibm::three
