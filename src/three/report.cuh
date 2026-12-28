#pragma once
#include "momentum.cuh"
#include <arborflow/three/solver.cuh>

namespace arborflow::three {
struct Sums {
    double volume,energy,derivative,momentum[6];
    double weak,flux,div,area,molecular,subgrid,power;
    double upwind,jump,gradDiv,normal;
    double minH,maxH,maxEddy,maxSpeed,courant,diffusive;
    double solid,solidArea,slip,band,invalid;
    double wholeFluidVolume,divergenceL1,speedL1,normalJumpL1,normalMeanL1;
};
template<class T> class Monitor {
public:
    void reset() { load_.fillBytes(0); }
    const Load* sampleLoad(Grid g,const Vec<T>* projected,const Boundary<T>* custom,
                           const Frame* frame,const Dual* moments,const Options& cfg,
                           const int* step,const SolveStats* status);
    const Report* collect(Grid g,const Vec<T>* u,const Vec<T>* w,const Vec<T>* massFlux,
                          const Vec<T>* rate,const Stress<T>* stress,const Boundary<T>* band,
                          double dt,double viscosity,const int* step,int changes,const SolveStats* status,
                          bool smooth=false);
private:
    gpu::DeviceArray<Sums> intermediate_;
    gpu::DeviceArray<std::uint8_t> whole_;
    gpu::DeviceArray<Report> result_{1};
    gpu::DeviceArray<Load> load_{1};
    gpu::DeviceArray<Tangent> partialMomentum_,centered_{1};
    gpu::DeviceArray<Dual> partialVolume_;
};
} // namespace arborflow::three
