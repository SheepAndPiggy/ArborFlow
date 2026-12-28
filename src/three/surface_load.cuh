#pragma once
#include "surface.cuh"
#include "pressure_trace.cuh"

namespace arborflow::three {
template<class T> class SurfaceQuadrature {
public:
    void observe(FacetMesh mesh,TraceData<T> data,const Vec<T>* velocity,TraceMotion motion,
                 const SurfaceSite* sites,int count,SurfaceSample<T>* output);
    SurfaceView<T> sample(FacetMesh mesh,TraceData<T> data,const Vec<T>* velocity,TraceMotion motion,
                          SurfaceRule rule=SurfaceRule::Distance);
private:
    gpu::DeviceArray<Tangent> normals_;
    gpu::DeviceArray<FacetLoad<T>> faces_;
    gpu::DeviceArray<SurfaceLoad<T>> partial_,total_;
};
template<class T>
void writeSurfaceSnapshot(const char* path,FacetMesh mesh,size_t vertices,SurfaceView<T> loads,
                          const Frame* frame,double time,double dt,double shift);
} // namespace arborflow::three
