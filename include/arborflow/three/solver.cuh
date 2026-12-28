#pragma once
#include "boundary.cuh"
#include <functional>
#include <memory>
#include <span>

namespace mesh { struct Geometry; }
namespace mesh3d { struct DeviceMesh3D; }

namespace arborflow::three {
// Static vertex offsets and a single design direction, before the
// prescribed motion. Both arrays are optional, on the current CUDA
// device and in input vertex order. Copied during construction.
struct SurfaceDesign {
    std::span<const Point> displacement{};
    std::span<const Point> direction{};
};
struct PressureOptions {
    double tolerance=1e-11;
    int maxIterations=1500;
    double multilevel=0.5;
};
struct SolveStats {
    int calls, iterations, maximum, failures;
};

struct Options {
    GridOptions grid;
    Body body;
    PressureOptions pressure;
    double dt=0.0005;
    Dual viscosity=0.001;
    Dual wale=0.5;
    Point background{};
    Tangent drive{}; // uniform acceleration applied to the fluid
    double epsilonCells=1;
    // Distance from the outer BDIM kernel edge to the first wall probe,
    // in finest-cell widths. Use 2 for the wider verification stencil.
    double probeGap=1;
    // Additional fluid-only refinement above h max|curl u|, in velocity
    // units. Zero disables the indicator. Decisions are not differentiated.
    double wakeTolerance=0;
    // 0 freezes the initial octree. For externally supplied frames call
    // regrid() explicitly. The physical wall is still measured every step.
    int adaptEvery=1;
    bool immersed=true, wallReconstruction=true;
    // Explicit promise for an external, time-independent wall callback.
    // Coincident traces must give identical geometry and wall kinematics.
    bool stationaryBoundary=false;
    // For prescribed wall motion along a fixed surface the callback
    // still runs each step. Its distances, fractions and support (and
    // their tangents) must remain constant until a regrid or reset.
    bool fixedMask=false;
    // An oriented zero-thickness mid-surface. BDIM-sigma sets the kernel
    // width and solid pressure floor. Keep body.stretch=0. A spanwise
    // bend mode requires physical mid-surface recovery below.
    bool membrane=false;
    // Keep the BDIM-sigma pressure layer, anchor velocity and stress at
    // the physical mid-surface rather than the offset numerical faces.
    bool membraneShift=false;
    // Wrap an imported compact body with its pivot, preserving a complete
    // uncut triangle mesh for distance queries and stress integration.
    bool periodicSurface=false;
    // Optional mass flux correction for the displaced BDIM-sigma layer.
    // Requires membraneShift. Fit a linear no-slip profile in a viscous
    // fluid and a constant profile in the inviscid limit.
    bool membraneMoment=false;
    // On layout updates, keep the numerical kernel and wall recovery
    // region of an imported surface at the finest level on both sides.
    bool wallBand=false;
    // Transfer the weak divergence along with the DG velocity. The
    // subsequent moving boundary and its pressure solve still apply.
    bool commutingTransfer=false;
    // C2 continuation of |mass flux| within 0.5% of the two-sided
    // RMS speed. Use the same option for primal and tangent rollouts.
    bool smoothUpwind=false;
    // Regularize competing background projections of an imported
    // closed solid. Use the same setting in primal and design runs.
    bool smoothSolid=false;
    double kernelCells() const { return membrane ? .5 : epsilonCells; }
};

// Each fixed world probe has five scalar channels. Invalid locations or
// an unconverged pressure solve have valid=0 and zero data channels.
template<class T> struct Probe {
    Vec<T> velocity;
    T pressure,valid;
};

struct Report {
    int step, leaves, mortars, changes;
    SolveStats pressure;
    double time, volume, minH, maxH;
    Dual energy;
    Tangent momentum;
    double weakDivergence, fluxDivergence, fluidDivergence;
    double molecularLoss, subgridLoss, momentumPower;
    // Closed semidiscrete budget only in an unmasked periodic box.
    double upwindLoss, jumpLoss, gradDivLoss, normalLoss, budgetError;
    std::uint64_t budgetValid; // no uninitialized padding in device reports
    double maxEddy, maxSpeed, courant, diffusive;
    double solidSlip, bandSlip, finite;
    // Absolute GLL integrals of the momentum stencil W on cells whose
    // nodes are all on the fluid side, and faces shared by two such cells.
    // For nonzero denominators use L*divergenceL1/speedL1 and
    // normalJumpL1/normalMeanL1 with the physical length L of the case.
    double wholeFluidVolume, divergenceL1, speedL1, normalJumpL1, normalMeanL1;
};

// Net force from the fluid on all immersed bodies at unit density.
// The first sample establishes the interval origin (valid=0).
struct Load {
    Tangent force,fluidMomentum;
    Dual fluidVolume;
    double interval;
    int step,initialized;
    std::uint64_t valid;
};

// Persistent material address on an input triangle (before BVH sorting).
// Components use FP64 so one contiguous CUDA tensor suffices. The weights
// at vertices A,B,C are (1-b-c,b,c). A closed solid allows only side +1.
struct SurfaceSite {
    double triangle,b,c,side;
};
// A single side, with the same fluid pressure reference as surfaceLoad().
// point stays on the material triangle. At startup only the pressure
// impulse divided by dt is available. Invalid samples are zero.
template<class T> struct SurfaceSample {
    T pressure;
    Vec<T> shear,normal,point;
    T pressureMean,valid,shearValid;
};

// Per original triangle. Pressure and viscous traction are area
// averages. Moment is the integral about the current body pivot.
// On a membrane these are the pressure difference and sum of tractions.
template<class T> struct FacetLoad {
    Vec<T> normal,viscous,moment;
    T area,pressure;
    double coverage;
};
template<class T> struct SurfaceLoad {
    Vec<T> pressureForce,viscousForce,moment;
    T area;
    double coverage,valid;
};
template<class T> struct SurfaceView {
    int count;
    const FacetLoad<T>* facets;
    const SurfaceLoad<T>* total;
    const T* pressureReference;
};
// The inverse-radius coordinate derives from the creeping-flow solution
// on smooth spheres. Select it explicitly for that regime.
enum class SurfaceRule { Distance, Stokes };

template<class T> using InitialLauncher=void (*)(Grid,const Options&,Vec<T>*);
// Add a spatially varying acceleration to the DG residual on the device.
// Called once per Heun stage, before immersion. A nonuniform load also
// needs its own force balance and wall-normal pressure data. sampleLoad()
// rejects these runs, and automatic wall pressure is marked invalid.
// The energy budget in report() covers the unforced operator as usual.
template<class T> using SourceLauncher=void (*)(Grid,const Options&,const Frame*,const int*,Vec<T>*);

// Optional stationary-wall traction correction, after BDIM and before
// each pressure projection. oldProjected is available on the predictor
// only. All pointers are on the device, and expire with this stage.
template<class T> struct WallStage {
    Grid grid;
    const Boundary<T>* boundary;
    const Vec<T> *oldProjected,*velocity,*trial;
    Vec<T>* candidate;
};
template<class T> using WallLauncher=std::function<void(const Options&,WallStage<T>)>;
// A prescribed wall model can reconstruct its own momentum stencil.
// The last buffer starts as a copy of projected. Do not overwrite U or M.
template<class T> using WallProfile=std::function<void(const Options&,Grid,const Boundary<T>*,
                                                       const Vec<T>* projected,Vec<T>* stencil)>;

// CUDA field views are borrowed until advance, reset, regrid or destruction.
// The internal grid uses ArborMesh dynamic refinement. An external IBM
// DeviceMesh3D is imported entirely on device. All launches use stream 0.
template<class T> class Solver {
public:
    Solver(Options options,InitialLauncher<T> initial=nullptr,BoundaryLauncher<T> boundary=nullptr);
    // External frames need matching roots. grid.level must cover the
    // deepest leaf across the run, including any later regrid. Only
    // this constructor accepts a shorter z span, with an unmasked
    // flow or a boundary callback using the actual span.
    Solver(Options options,const mesh3d::DeviceMesh3D& mesh,
           InitialLauncher<T> initial=nullptr,BoundaryLauncher<T> boundary=nullptr,
           WallLauncher<T> traction={},WallProfile<T> profile={},SourceLauncher<T> source=nullptr);
    // Closed oriented solid, or an oriented mid-surface (membrane).
    // Inputs are in world coordinates. The motion is
    // relative to options.body.origin. Keep the mesh inside the box or
    // explicitly request periodicSurface for a compact moving body.
    // Optional y-only spanwise displacement, in reference vertex order.
    // Copied during construction, scaled by body.bend*sin(2*pi*f*t).
    // With this mode, design changes must keep the reference z stations.
    // Supply a design direction only to the directional solver.
    Solver(Options options,const mesh::Geometry& wall,InitialLauncher<T> initial=nullptr,
           std::span<const double> spanMode={},SurfaceDesign design={});
    ~Solver();
    // Each optional control is a device scalar held for this interval.
    // The bend rate requires a supplied span mode. Reset clears both
    // integrated increments and the flow.
    void advance(int steps,const T* spinOffset=nullptr,const T* bendSpeed=nullptr);
    void sample(const Point* deviceCoordinates,int count,Probe<T>* deviceOutput) const;
    void reset();
    void regrid(const mesh3d::DeviceMesh3D& mesh);
    Grid grid() const;
    // Weakly solenoidal mixture used for momentum balance and RT1 flux.
    // With membraneMoment this includes the fitted exterior mass weight.
    const Vec<T>* projected() const;
    const Vec<T>* velocity() const;
    const Vec<T>* transportFlux() const;
    const Boundary<T>* boundary() const;
    // Last projection's impulse coefficients, cell-major normalized Q1.
    const double* pressureImpulse() const;
    const double* pressureTangent() const;
    // Local mean-preserving Q2 reconstruction of modified pressure,
    // 27 nodal samples per cell. Does not advance or project the flow.
    void pressureField(T* deviceOutput) const;
    void wallShear(WallSample<T>* deviceOutput) const;
    // One estimate at each wall foot, 27 entries per leaf. Both wall
    // APIs subtract the mu0-weighted mean of pressureField(). Invalid
    // entries are zero. See docs/three/pressure.md for the assumptions.
    void wallPressure(PressureTrace<T>* deviceOutput) const;
    // User-supplied sites with prescribed pressure Neumann data.
    void sampleWallPressure(const PressureSite<T>* sites,int count,PressureTrace<T>* output) const;
    // Fixed material sites on an imported mesh. Side +1 follows the
    // triangle normal, -1 observes the reverse side of a membrane.
    void sampleSurface(const SurfaceSite* sites,int count,SurfaceSample<T>* output) const;
    // Instantaneous fluid-on-body stress integral for a posed triangle
    // mesh. Device results are borrowed until the next observation or
    // state change. Check total->valid before use. At startup multiply
    // by dt to obtain the pressure impulse. Independent of sampleLoad().
    SurfaceView<T> surfaceLoad(SurfaceRule rule=SurfaceRule::Distance) const;
    // Re-evaluate viscous and WALE stresses at the current W, not the
    // most recent predictor. Borrowed until the next momentum evaluation.
    const Stress<T>* stressField() const;
    // Device result valid until the next load sample or reset. Diagnostics,
    // probes and file output do not consume a load sampling interval.
    const Load* sampleLoad();
    const Report* observe();
    Report report();
    void writeVtu(const char* path);
    // Posed triangles, one-sided stresses, load and coverage.
    void writeSurfaceVtu(const char* path) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
using Flow=Solver<double>;
using DifferentiableFlow=Solver<Dual>;
} // namespace arborflow::three
