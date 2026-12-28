#pragma once
#include "mesh.cuh"
namespace arborflow {
// Q2 Gauss-Lobatto weights normalized to sum to one.
__device__ inline double weight(int i) { return i==1 ? 2./3 : 1./6; }
__device__ inline int faceNode(int cell, int axis, int l, int t) {
    return cell*9+(axis==0 ? 3*t+l : 3*l+t);
}
void massFlux(const Cell* cells, int count, const Velocity* projected, Velocity* flux);
void predict(const Cell* cells, int count, const Velocity* old, const Velocity* stage,
             const Velocity* flux, Dual viscosity, double dt, Velocity* freeFlow);
void immerse(const Cell* cells, int count, const Boundary* boundary,
             const Velocity* freeFlow, Velocity* immersed);
} // namespace arborflow
