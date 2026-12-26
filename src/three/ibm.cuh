#pragma once
#include "basis.cuh"
#include <diffibm/three/boundary.cuh>

namespace diffibm::three {
template<class T>
void measure(Grid g,const Frame* frame,double epsilon,Boundary<T>* b);
template<class T>
void mobility(Grid g,const Boundary<T>* b,T* fluid,double* w,double* dw);
template<class T>
void immerse(Grid g,const Boundary<T>* b,const Vec<T>* freeFlow,Vec<T>* immersed);
template<class T>
void fluidSupport(Grid g,double epsilon,const Boundary<T>* band,T* support);
template<class T>
void recover(Grid g,double epsilon,int resolution,const Boundary<T>* band,
             const T* support,const Vec<T>* projected,Vec<T>* physical,double gap=1);
template<class T>
void shear(Grid g,double epsilon,int resolution,const Boundary<T>* band,
           const T* support,const Vec<T>* projected,T viscosity,WallSample<T>* out,double gap=1);
} // namespace diffibm::three
