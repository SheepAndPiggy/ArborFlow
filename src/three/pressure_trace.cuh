#pragma once
#include "bend.cuh"
#include "visibility.cuh"
#include <arborflow/three/solver.cuh>
#include <DeviceArray.hpp>

namespace arborflow::three {
template<class T> struct TraceData {
    Grid grid;
    int resolution;
    double epsilon,gap;
    const T *pressure,*support;
    const SolveStats* status;
    const T* reference=nullptr;
    double shift=0; // offset from the physical to the numerical wall
    Visibility sight{};
};
template<class T> struct PressureMoment {
    T integral,volume;
    __device__ PressureMoment operator+(PressureMoment other) const {
        return {integral+other.integral,volume+other.volume};
    }
};

template<class T>
void fluidPressureReference(Grid g,const Boundary<T>* band,const T* p,
                            gpu::DeviceArray<PressureMoment<T>>& partial,T* out);
struct TraceMotion {
    const Frame* frame;
    SpanMode mode;
    Point background;
    Tangent drive;
    Dual nu;
    double dt;
    bool initial,uniform,stationary,custom,periodic;
};

template<class T>
void pressureAtSites(TraceData<T> data,const PressureSite<T>* sites,int count,PressureTrace<T>* output);
template<class T>
void pressureAtFeet(TraceData<T> data,const Boundary<T>* band,const Vec<T>* u,
                    TraceMotion motion,PressureTrace<T>* output);
} // namespace arborflow::three
