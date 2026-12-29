#pragma once
#include "operators.cuh"
#include "poisson.cuh"
#include <span>

namespace arborflow::three::resolved {

// At each RK stage a prescribed volume source may add to 'rate' on
// the current CUDA stream. The uniform body force is added separately.
template<class T> using Source = void (*)(Mesh,double time,Vec<T>* rate);
template<class T> struct Physics {
    T nu,cw;
    Vec<T> drive;
    double dt;
    Source<T> source=nullptr;
};

template<class T> class Momentum {
public:
    explicit Momentum(Mesh mesh);
    // Requires the normal-compatible state returned by Projection.
    void evaluate(const Vec<T>* velocity,const Vec<T>* transport,T nu,T cw,Vec<T>* rate);
    const Stress<T>* stress() const {return stress_.data();}
    const Stress<T>* evaluateStress(const Vec<T>* velocity,T nu,T cw);
private:
    Mesh m_;
    double penaltyScale_;
    gpu::DeviceArray<Vec<T>> lifts_;
    gpu::DeviceArray<Stress<T>> stress_;
};

// One global pressure projection for both spaces. At fixed geometry
// the tangent uses exactly the same matrix as the primal field.
template<class T> class Projection {
public:
    explicit Projection(Mesh m) : mesh_(m),inverse_(m),q_(m.layout.count()) {}
    void apply(Vec<T>* velocity);
    const Pressure* impulse() const {return q_.data();}
    const Pressure* derivative() const {return dq_.data();}
private:
    Mesh mesh_;
    Poisson inverse_;
    gpu::DeviceArray<Pressure> q_,dq_;
};

template<class T> class Solver {
public:
    Solver(Layout grid,Physics<T> physics);
    // Device array of 27 velocities per element in the order of mesh().
    // Boundary traces and the initial divergence are constrained here.
    void initialize(const Vec<T>* initial);
    // A completed, already-projected state on the same grid. The last
    // pressure impulse is unavailable until the next time step.
    void restore(std::span<const Vec<T>> state,int completed);
    // Optional device output: time-integrated fluid traction on the plates
    // per unit area over this call. layout.wallNodes() entries in order
    // [lower/upper][z cell][x cell][z node][x node]. Pressure uses the
    // projection gauge. Empty span skips all boundary diagnostics.
    void advance(int steps,std::span<Vec<T>> wallImpulse={});
    Mesh mesh() const {return grid_.view();}
    Physics<T> physics() const {return physics_;}
    const Vec<T>* velocity() const {return state_.data();}
    const Vec<T>* transport() const {return flux_.data();}
    const Pressure* impulse() const {return hasImpulse_ ? projection_.impulse() : nullptr;}
    const Stress<T>* stress() {return momentum_.evaluateStress(velocity(),physics_.nu,physics_.cw);}
    int step() const {return step_;}
    double time() const {return step_*physics_.dt;}
private:
    ChannelGrid grid_;
    Physics<T> physics_;
    Projection<T> projection_;
    Momentum<T> momentum_;
    gpu::DeviceArray<Vec<T>> state_,flux_,stage_,rate_;
    int step_=-1;
    bool hasImpulse_=false;
};

} // namespace arborflow::three::resolved
