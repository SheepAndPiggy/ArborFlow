#pragma once
#include "projection.cuh"

namespace arborflow::three {
template<class T>
void sampleField(Grid g,int resolution,const Vec<T>* v,const T* support,
                 const Projection& projection,double dt,const Point* xyz,int n,Probe<T>* out);
} // namespace arborflow::three
