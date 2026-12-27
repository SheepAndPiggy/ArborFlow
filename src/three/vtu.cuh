#pragma once
#include "les.cuh"
#include "mixed.cuh"
#include <diffibm/three/solver.cuh>

namespace diffibm::three {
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
} // namespace diffibm::three
