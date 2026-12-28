#pragma once
#include "three/forest.cuh"
#include "three/ibm.cuh"
#include <arborflow/three/solver.cuh>
#include <cfloat>

namespace aero {
using namespace arborflow::three;
constexpr double chord=.25, nose=.375;
struct Shape {
    double y,d,dd;
};
__host__ __device__ Shape curve(double t) {
    // NASA TMR's closed trailing edge, x/c=t^2.
    constexpr double a=.298222773,b=-.127125232,c=-.357907906,d=.291984971,e=-.105174606,k=.594689181;
    double x=t*t;
    return {t==1. ? 0. : k*(a*t+x*(b+x*(c+x*(d+e*x)))),
            k*(a+t*(2*b+x*(4*c+x*(6*d+8*e*x)))),
            k*(2*b+x*(12*c+x*(30*d+56*e*x)))};
}

// A closed section extruded over exactly one periodic span. Only
// refinement uses these triangles. The physical mask and all wall
// samples use the analytic polynomial, even between vertices.
__global__ void tessellate(int panels,double center,double span,surface::TriangleD* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=4*panels) return;
    auto a=k/2;
    for(int i=0;i<3;i++) {
        int j=(a+(i==2 || ((k&1) && i==1)))%(2*panels);
        double t=sin(.5*pi*(j<panels ? j : 2*panels-j)/panels);
        auto p=out[k].v[i];
        p[0]=nose+chord*t*t;
        p[1]=center+(j<panels ? 1 : -1)*chord*curve(t).y;
        p[2]=(k&1 ? i!=2 : i==1) ? span : 0.;
    }
}
inline void refine(Forest& forest,int n,double center,double span) {
    int panels=3*n;
    gpu::DeviceArray<surface::TriangleD> triangles(4*panels);
    tessellate<<<blocks(triangles.size()),threads>>>(panels,center,span,triangles.data());
    gpu::check(cudaGetLastError(),"tessellate the airfoil");
    forest.update(std::span<const surface::TriangleD>{triangles.data(),triangles.size()});
}

template<class F>
__device__ double bisect(F f,double a,double b) {
    for(int j=0;j<54;j++) {
        double s=.5*(a+b);
        if(f(s)<=0) a=s;
        else b=s;
    }
    return .5*(a+b);
}
// Half the derivative of squared distance is F=2t(t^2-x)+(Y-y)Y'.
// On 0<=y<=1 the minimum Bernstein coefficient of F''' exceeds 7.
// F'' increases from -.08045 to a positive value before .007.
// Thus F' can decrease by at most .00057. Except in a thin strip
// near the center of curvature it suffices to bracket a single minimum.
__device__ double nearest(double x,double y) {
    auto F=[&](double t) {
        auto f=curve(t);
        return 2*t*(t*t-x)+(f.y-y)*f.d;
    };
    auto G=[&](double t) {
        auto f=curve(t);
        return 6*t*t-2*x+f.d*f.d+(f.y-y)*f.dd;
    };
    double dg=G(0.);
    if(dg>0. && dg<.0006) {
        auto H=[&](double t) {
            auto f=curve(t);
            double u=t*t;
            double third=.594689181*t*(-24*.357907906+u*(120*.291984971-u*336*.105174606));
            return 12*t+3*f.d*f.dd+(f.y-y)*third;
        };
        double m=bisect(H,0.,.007);
        if(G(m)<0.) {
            double b=bisect([&](double t) {return -G(t);},0.,m);
            double c=bisect(G,m,1.);
            if(F(b)>0. && F(c)<0.) {
                double p=bisect(F,0.,b),q=bisect(F,c,1.);
                auto squared=[&](double t) {
                    double a=t*t-x,b=curve(t).y-y;
                    return a*a+b*b;
                };
                return squared(p)<squared(q) ? p : q;
            }
        }
    }
    if(F(1.)<=0.) return 1.;
    double t=bisect(F,0.,1.);
    return t<DBL_EPSILON && y==0. ? 0. : t;
}
__device__ Boundary<double> distance(double x,double y,double eps) {
    Boundary<double> b{};
    if(x< -2*eps/chord || x>1.+2*eps/chord || fabs(y)>.06+2*eps/chord)
        return moments(b,2*eps,eps);
    double flip=y<0?-1.:1.;
    y=fabs(y);
    double t=nearest(x,y);
    auto f=curve(t);
    double dx=x-t*t,dy=y-f.y;
    double u=2*t,v=f.d;
    double r=sqrt(u*u+v*v);
    double d=(u*dy-v*dx)/r;
    if(t==1. && (dx||dy)) {
        d=sqrt(dx*dx+dy*dy);
        b.normal={dx/d,flip*dy/d,0};
    } else if(t==1.) {
        b.normal={1.,0.,0};
    } else b.normal={-v/r,flip*u/r,0};
    b=moments(b,chord*d,eps);
    // At the exact symmetry plane two closest faces can carry
    // opposite transverse normals. Average their first moment
    // vectors. There is no unique same-side ghost ray there.
    if(y<32*DBL_EPSILON && t>0. && t<1. && d<0.) {
        b.mu1*=fabs(b.normal.x);
        b.normal={copysign(1.,b.normal.x),0.,0.};
        b.extension=0.;
    }
    return b;
}
__global__ void wallKernel(Grid g,const Frame* frame,double eps,Boundary<double>* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.locations) return;
    int k=g.representative(i);
    auto p=g.cells[k/nodes].node(k%nodes);
    auto b=distance((p.x-nose)/chord,(p.y-frame->center.y.v)/chord,eps);
    for(int j=k;j>=0;j=g.next(j)) out[j]=b;
}
inline void band(Grid g,const Frame* frame,double eps,const int*,double,Boundary<double>* out) {
    wallKernel<<<blocks(g.locations),threads>>>(g,frame,eps,out);
}
} // namespace aero
