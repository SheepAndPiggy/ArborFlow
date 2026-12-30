#pragma once
#include "normal_matrix.cuh"

namespace arborflow::three::sharp {
template<class T> class Advance;

struct Iteration {
    double initial,remaining,rho,alpha,beta,compatibility;
    int steps,status,predicted;
};

// Fixed geometry pressure solve on the union of both finite element
// spaces. One connected fluid. A traction outlet fixes absolute pressure.
template<class T> class Projection {
public:
    // A borrowed device metric H is allowed when all velocity components
    // share the same scalar basis. The caller updates it before project().
    explicit Projection(Coupling<T> op,bool cache=false,MatrixWork* scratch=nullptr,
                        const Symmetric<T>* metric=nullptr);
    void rebuild(Coupling<T> op,MatrixWork* scratch);
    std::size_t cacheBytes() const {return matrix_.bytes()+sizeof(double)*auxiliary_.size();}
    bool deviceLoop() const {return grid_>0;}
    // velocity: mass-orthonormal coefficients. prescribed: test integrals
    // of the outward velocity at the physical boundaries, not point values.
    void project(Vec<T>* velocity,const T* prescribed=nullptr,double rtol=1.e-10,
                 double atol=1.e-11,int limit=2048,const double* guess=nullptr);
    const T* impulse() const {return q_.data();}
    Iteration stats(bool derivative=false) const {return stats_[derivative];}
private:
    friend class Advance<T>;
    int grid_=0;
    int coarseSteps_=0;
    void apply(const double* p);
    void configureGrid();
    void iterate(double rtol,double atol,int limit);
    Coupling<T> op_;
    bool cache_;
    const Symmetric<T>* metric_;
    NormalMatrix matrix_;
    gpu::DeviceArray<double> auxiliary_;
    gpu::DeviceArray<double> inverse_,r_,z_,p_,ap_,x_;
    gpu::DeviceArray<double2> partial_;
    gpu::DeviceArray<Point> work_;
    gpu::DeviceArray<Iteration> iteration_{1};
    gpu::DeviceArray<T> q_,rhs_;
    gpu::DeviceArray<T> extendedRhs_;
    gpu::DeviceArray<double> expanded_,product_;
    gpu::DeviceArray<Vec<T>> correction_;
    Iteration stats_[2]{};
};
} // namespace arborflow::three::sharp
