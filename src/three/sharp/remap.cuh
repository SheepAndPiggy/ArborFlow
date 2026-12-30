#pragma once
#include "field.cuh"
#include "affine_map.cuh"
#include "overlap.cuh"
#include "projection.cuh"
#include "weak.cuh"

namespace arborflow::three::sharp {

template<class T> struct MeanConstraint {
    Vec<T> integral; // exact source integral over this destination group
    Vec<T> defect;   // integral minus the unconstrained L2 projection
    T energy; // relative kinetic energy, including the physical mass metric
};

template<class T> struct TransferReport {
    Vec<T> projectedGap,remainingGap;
    T mappedEnergy,projectedEnergy,finalEnergy;
};
template<class T> class Advance;

// Conservative mixed mass on the common refinement. Source and target
// are relative velocities, with homogeneous wall traces in their own
// material axes. No projection of the pressure is implied.
template<class T> class Remap {
public:
    void apply(Overlay<T> map,Space<T> from,const Vec<T>* u,Space<T> to,Vec<T>* result,
               const AffineStage<T>* frame=nullptr);
    const MeanConstraint<T>* means() const {return means_.data();}
    const TransferReport<T>* report() const {return report_.data();}
private:
    friend class Advance<T>;
    void constrain(Overlay<T> map,Space<T> target,Projection<T>& pressure,Vec<T>* u,const T* bc,
                   const AffineStage<T>* frame);
    gpu::DeviceArray<Vec<T>> first_,second_;
    gpu::DeviceArray<TransferReport<T>> report_;
    gpu::DeviceArray<T> coefficients_;
    gpu::DeviceArray<Field<T>> field_;
    gpu::DeviceArray<weak::Moments<T>> moments_;
    gpu::DeviceArray<MeanConstraint<T>> means_;
    gpu::DeviceArray<double> coverage_;
    gpu::DeviceArray<int> status_;
};
} // namespace arborflow::three::sharp
