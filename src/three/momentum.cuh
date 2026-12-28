#pragma once
#include "les.cuh"

namespace arborflow::three {
template<class T> class Momentum {
public:
    // u is the DG momentum field, flow is the paired RT1 mass flux.
    // The SGS viscosity is masked in the solid when fluid is provided.
    void evaluate(Grid grid, const Vec<T>* u, const Vec<T>* flow, const T* fluid,
                  T viscosity, T cw, Vec<T>* rate,bool smooth=false);
    const Stress<T>* evaluateStress(Grid grid,const Vec<T>* u,const T* fluid,T viscosity,T cw);
    const Stress<T>* stress() const { return stress_.data(); }
private:
    gpu::DeviceArray<Vec<T>> lifts_;
    gpu::DeviceArray<Stress<T>> stress_;
};
} // namespace arborflow::three
