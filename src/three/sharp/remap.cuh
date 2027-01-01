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
template<class T> class TipAdvance;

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
    friend class TipAdvance<T>;
    Vec<T>* representative(Space<T> s,int axis,gpu::DeviceArray<Vec<T>>& column);
    void compensate(Space<T> s,Vec<T>* u,int x,int y,const AffineStage<T>* frame);
    // Correction directions must satisfy the same homogeneous pressure
    // constraints as the target velocity, including any extra tip modes.
    template<class Project>
    void constrain(Overlay<T> map,Space<T> s,Vec<T>* u,const T* bc,const AffineStage<T>* frame,
                   Project project) {
        int x=-1,y=-1;
        for(int d=0;d<3;d++)if(map.current.tree.grid.isPeriodic(d)) {
            if(x<0)x=d;
            else y=d;
        }
        if(x>=0)project(representative(s,x,first_),nullptr);
        if(y>=0)project(representative(s,y,second_),nullptr);
        project(u,bc);
        compensate(s,u,x,y,frame);
    }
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
