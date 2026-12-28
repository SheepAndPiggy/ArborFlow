#pragma once
#include "les.cuh"
#include "mixed.cuh"
#include <arborflow/three/solver.cuh>

namespace arborflow::three {
template<class T>
struct Snapshot {
    Grid grid;
    const Vec<T> *velocity,*projected,*flux;
    const Pressure *pressure,*derivative;
    const T *reconstructed,*reference;
    const Stress<T>* stress;
    const Boundary<T>* wall;
    const WallSample<T>* samples;
    const PressureTrace<T>* traces;
    double dt,time,nu,epsilon,sheetHalfWidth,solidMobility,probeStep,probeGap,wallShift;
    const T* sheetScale;
};
template<class T> void writeSnapshot(const char* path,Snapshot<T> data);
} // namespace arborflow::three
