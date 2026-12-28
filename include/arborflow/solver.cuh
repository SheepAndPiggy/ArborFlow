#pragma once
#include "boundary.cuh"
#include <memory>

namespace arborflow {
enum class Initial { Uniform, TaylorGreen, Shear };
struct Config {
    int n=32;
    double dt=0.0015;
    Dual viscosity=0.002;
    Motion motion{};
    double epsilonCells=1;
    bool wallReconstruction=true;
    Initial initial=Initial::Uniform;
    Vector background{};
    int maxIterations=0; // 0 selects max(320, 10*n)
    double tolerance=1e-12;
};
using InitialLauncher=void (*)(const Config&, const Cell*, Velocity*);
struct Diagnostics {
    int steps, maxIterations, failures;
    double time;
    Dual energy; // integral of mu0 |projected|^2 / 2
    double weakDivergence, interiorDivergence, solidSlip, bandSlip; // projected field
    double stencilWeakDivergence, fluidInteriorDivergence; // reconstructed field
    double fluxDivergence, maxFluxJump; // RT1 advecting flux
};
struct Node {
    double x,y;
    Velocity velocity, projected;
    Dual pressure, mu0;
    Dual wallShear; // signed stress at the wall foot, only valid inside the band
    bool shearValid;
};

// All fields are solver-owned. Default CUDA stream. advance() does not
// download data. Check diagnostics() at an output boundary before using fields.
class Solver {
public:
    explicit Solver(Config config, BoundaryLauncher custom=nullptr, InitialLauncher initial=nullptr);
    ~Solver();
    void advance(int steps);
    Diagnostics diagnostics() const;
    // Reconstructed momentum stencil. Values inside the body are ghost data.
    const Velocity* velocity() const;
    // Smoothed BDIM field satisfying the discrete divergence constraint.
    const Velocity* projected() const;
    const Velocity* transportFlux() const;
    const Cell* cells() const;
    const Boundary* boundary() const;
    // Write 9*n*n records on the device in cell-major, x-fastest order.
    void snapshot(Node* deviceOutput) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace arborflow
