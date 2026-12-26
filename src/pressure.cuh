#pragma once
#include "dg.cuh"

namespace diffibm {
// Pressure basis (1,xi,eta,xi*eta) on [-1,1]^2. q = dt/h * modified pressure.
struct Modes { double c,x,y,xy; };
__device__ inline Modes operator+(Modes a, Modes b) {
    return {a.c+b.c,a.x+b.x,a.y+b.y,a.xy+b.xy};
}
__device__ inline Modes operator-(Modes a, Modes b) {
    return {a.c-b.c,a.x-b.x,a.y-b.y,a.xy-b.xy};
}
__device__ inline Modes operator*(Modes a, double b) {
    return {a.c*b,a.x*b,a.y*b,a.xy*b};
}
__device__ inline Modes product(Modes a, Modes b) {
    return {a.c*b.c,a.x*b.x,a.y*b.y,a.xy*b.xy};
}
__device__ inline double dot(Modes a, Modes b) {
    return a.c*b.c+a.x*b.x+a.y*b.y+a.xy*b.xy;
}

// G = h grad_DG with central trace. At an end node the lifting is
// sign * (p_exterior - p_interior) / (2 w_end).
__device__ inline Vector gradient(const Cell& cell, int c, int i, int j, const Modes* p) {
    double x=i-1, y=j-1;
    auto a=p[c];
    double gx=2*(a.x+y*a.xy), gy=2*(a.y+x*a.xy);
    if(i!=1) {
        auto b=p[cell.neighbor[i/2]];
        gx+=3*x*((b.c-a.c)+y*(b.y-a.y)-x*((b.x+a.x)+y*(b.xy+a.xy)));
    }
    if(j!=1) {
        auto b=p[cell.neighbor[2+j/2]];
        gy+=3*y*((b.c-a.c)+x*(b.x-a.x)-y*((b.y+a.y)+x*(b.xy+a.xy)));
    }
    return {gx,gy};
}

// B = G^T W is minus h times the weak divergence (cell average scaling).
// The same loop computes diag(B mobility G) including exterior lifts.
template<bool diagonal=false>
__device__ inline Modes transpose(const Cell& cell, int c, const Vector* u,
                                  const Dual* mobility=nullptr) {
    Modes sum{};
    for(int axis=0;axis<2;axis++) {
        for(int t=0;t<3;t++) {
            double a=0,b=0;
            for(int l=0;l<3;l++) {
                int k=faceNode(c,axis,l,t);
                double s=l-1, g0=-3*s, g1=l==1 ? 2 : -1;
                if constexpr(diagonal) {
                    a+=weight(l)*g0*g0*mobility[k].v;
                    b+=weight(l)*g1*g1*mobility[k].v;
                } else {
                    double v=weight(l)*(axis==0 ? u[k].x : u[k].y);
                    a+=g0*v;
                    b+=g1*v;
                }
                if(l==1) continue;
                int other=cell.neighbor[2*axis+l/2];
                int remote=faceNode(other,axis,2-l,t);
                if constexpr(diagonal) {
                    double lift=weight(l)*9*mobility[remote].v;
                    a+=lift;
                    b+=lift;
                } else {
                    double lift=weight(l)*g0*(axis==0 ? u[remote].x : u[remote].y);
                    a+=lift;
                    b+=s*lift;
                }
            }
            double z=t-1;
            if constexpr(diagonal) z*=z;
            Modes m=axis==0 ? Modes{a,b,z*a,z*b} : Modes{a,z*a,b,z*b};
            sum=sum+m*weight(t);
        }
    }
    return sum;
}

struct Convergence {
    double rho, target, alpha, beta;
    int active, iterations, maxIterations, failures;
};
class Projection {
public:
    explicit Projection(int count);
    void prepare(const Cell* cells, const Boundary* boundary);
    void project(const Cell* cells, Velocity* u, int limit, double tolerance, bool tangent);
    const Modes* pressure() const { return q_.data(); }
    const Modes* tangentPressure() const { return dq_.data(); }
    const Convergence* status() const { return state_.data(); }
private:
    int count_;
    gpu::DeviceArray<Dual> mobility_;
    gpu::DeviceArray<Modes> inverse_, q_, dq_, r_, p_, ap_;
    gpu::DeviceArray<Vector> work_;
    gpu::DeviceArray<double> partial_;
    gpu::DeviceArray<Convergence> state_;
};
} // namespace diffibm
