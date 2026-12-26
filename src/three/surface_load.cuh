#pragma once
#include "surface.cuh"
#include "pressure_trace.cuh"

namespace diffibm::three {
template<class T> class SurfaceQuadrature {
public:
    SurfaceView<T> sample(FacetMesh mesh,TraceData<T> data,const Vec<T>* velocity,TraceMotion motion);
private:
    gpu::DeviceArray<FacetLoad<T>> faces_;
    gpu::DeviceArray<SurfaceLoad<T>> partial_,total_;
};
} // namespace diffibm::three
