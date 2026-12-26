#pragma once
#include "mesh.cuh"
#include <diffibm/solver.cuh>

namespace diffibm {
void reconstruct(const Cell* cells, const int* inverse, int n, double width,
                 const Boundary* band, const Velocity* projected, Velocity* physical);
void recoverShear(const int* inverse, int n, double width, Dual viscosity,
                  const Boundary* band, const Velocity* velocity, Node* result);
} // namespace diffibm
