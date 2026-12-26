#pragma once
#include "boundary.cuh"
#include <memory>

namespace diffibm {
enum class Initial { Uniform, TaylorGreen, Shear };
struct Config {
    int n=32;
    double dt=0.0015;
    Dual viscosity=0.002;
    Motion motion{};
    double epsilonCells=1;
    Initial initial=Initial::Uniform;
    Vector background{};
    int maxIterations=0; // 0 selects max(320, 10*n)
    double tolerance=1e-12;
};
struct Diagnostics {
    int steps, maxIterations, failures;
    double time;
    Dual energy; // integral of mu0 |u|^2 / 2
    double weakDivergence, interiorDivergence, solidSlip, bandSlip;
};
struct Node {
    double x,y;
    Velocity velocity;
    Dual pressure, mu0;
};

// All fields are solver-owned. Default CUDA stream. advance() does not
// download data. Check diagnostics() at an output boundary before using fields.
class Solver {
public:
    explicit Solver(Config config, BoundaryLauncher custom=nullptr);
    ~Solver();
    void advance(int steps);
    Diagnostics diagnostics() const;
    const Velocity* velocity() const;
    const Cell* cells() const;
    const Boundary* boundary() const;
    // Write 9*n*n records on the device in cell-major, x-fastest order.
    void snapshot(Node* deviceOutput) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace diffibm
