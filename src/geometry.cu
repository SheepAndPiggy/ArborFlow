#include "mesh.cuh"
#include <arborflow/boundary.cuh>

namespace arborflow {
namespace {
__device__ Dual periodic(Dual x) { return x-nearbyint(x.v); }

// Closest point z_i = a_i^2 y_i / (a_i^2 + lambda). In the tubular
// neighborhood lambda > -min(a_i^2). Differentiate the constraint, not bisection.
__device__ Velocity foot(Velocity y, Dual aa, Dual bb, double lo) {
    double hi=sqrt(aa.v*y.x.v*y.x.v+bb.v*y.y.v*y.y.v);
    for(int k=0;k<56;++k) {
        double m=0.5*(lo+hi);
        double u=y.x.v/(aa.v+m), v=y.y.v/(bb.v+m);
        if(aa.v*u*u+bb.v*v*v>1) lo=m;
        else hi=m;
    }
    Dual l=hi;
    Dual u=y.x/(aa+l), v=y.y/(bb+l);
    Dual f=aa*u*u+bb*v*v-1;
    double slope=-2*(aa.v*u.v*u.v/(aa.v+hi)+bb.v*v.v*v.v/(bb.v+hi));
    l.d=-f.d/slope;
    return {aa*y.x/(aa+l),bb*y.y/(bb+l)};
}

__device__ Boundary sample(double x, double y, Motion m, double time, double eps) {
    Boundary b{};
    if(m.radius.v==0) {
        b.distance=1;
        b.mu0=1;
        return b;
    }
    double omega=2*pi*m.frequency;
    double phase=omega*time;
    Dual c=cosine(m.spin*time), s=sine(m.spin*time);
    Dual stretch=exponential(m.stretch*sin(phase));
    Dual rate=m.stretch*(omega*cos(phase));
    Dual a=m.radius*stretch, r=m.radius/stretch;
    Dual dx=periodic(x-m.x0-m.speed*time);
    Dual dy=periodic(y-m.y0-m.heave*sin(phase));
    Velocity p{c*dx+s*dy,c*dy-s*dx};
    // The extension V = center' + R' R^T (x-center) + R diag(rate,-rate) p
    // has identically zero divergence, including in the kernel band.
    b.wall={m.speed-m.spin*dy+rate*(c*p.x+s*p.y),
            m.heave*(omega*cos(phase))+m.spin*dx+rate*(s*p.x-c*p.y)};
    double radius2=dx.v*dx.v+dy.v*dy.v;
    Dual small=a.v<r.v ? a : r, large=a.v<r.v ? r : a;
    Dual reach=small*small/large;
    // Stay strictly inside the reach, tapering continuously when the
    // full two-epsilon ghost layer would touch the medial axis.
    Dual depth=reach.v>=3*eps ? Dual(2*eps) : (reach+eps)*0.5;
    double outer=large.v+eps, inner=small.v-depth.v;
    if(radius2>=outer*outer) { b.distance=eps; b.mu0=1; return b; }
    if(radius2<=inner*inner) { b.distance=-depth; return b; }

    // |distance| >= |lambda| / max(a,r). Guard the medial axis where
    // the closest point is not unique. The solver requires eps < min^2/max.
    double lo=-depth.v*large.v;
    double u=a.v*p.x.v/(a.v*a.v+lo), v=r.v*p.y.v/(r.v*r.v+lo);
    if(u*u+v*v<=1) { b.distance=-depth; return b; }
    auto z=foot(p,a*a,r*r,lo);
    Velocity g{z.x/(a*a),z.y/(r*r)};
    Velocity n=g*(1/root(norm2(g)));
    b.normal={c*n.x-s*n.y,s*n.x+c*n.y};
    b.wallStrain=-4*rate*n.x*n.y;
    b.wallNormalDerivative={rate*(c*n.x+s*n.y)-m.spin*b.normal.y,
                            rate*(s*n.x-c*n.y)+m.spin*b.normal.x};
    Dual d=(p.x-z.x)*n.x+(p.y-z.y)*n.y;
    return moments(b,d,eps,depth);
}
__global__ void geometry(const Cell* cells, int size, Motion motion, double epsilonCells,
                         const int* step, double dt, Boundary* boundary) {
    int k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k>=size) return;
    Cell cell=cells[k/9];
    double x=cell.x+0.5*cell.h*(k%3), y=cell.y+0.5*cell.h*(k/3%3);
    boundary[k]=sample(x,y,motion,*step*dt,cell.h*epsilonCells);
}
}
void measure(const Cell* cells, int count, Motion motion, double epsilonCells,
             const int* step, double dt, Boundary* boundary) {
    geometry<<<blocks(9*count),threads>>>(cells,9*count,motion,epsilonCells,step,dt,boundary);
    gpu::check(cudaGetLastError(),"moving geometry");
}
} // namespace arborflow
