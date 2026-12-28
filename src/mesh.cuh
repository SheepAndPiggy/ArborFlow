#pragma once
#include <arborflow/types.cuh>
#include <DeviceArray.hpp>

namespace arborflow {
constexpr int threads=128;
inline int blocks(int n) { return (n+threads-1)/threads; }
constexpr double pi=3.14159265358979323846;
gpu::DeviceArray<Cell> makeGrid(int n, gpu::DeviceArray<int>* map=nullptr);
void measure(const Cell* cells, int count, Motion motion, double epsilonCells,
             const int* step, double dt, Boundary* boundary);
} // namespace arborflow
