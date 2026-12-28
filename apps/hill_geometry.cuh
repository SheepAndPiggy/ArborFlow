#pragma once
#include "three/forest.cuh"
#include "three/ibm.cuh"
#include <arborflow/three/solver.cuh>
#include <cfloat>

namespace hill {
using namespace arborflow::three;
constexpr double H=1./9.,ceiling=3.036,bed=1./3.,top=bed+ceiling*H;
constexpr double target=(ceiling-1)*H;
struct Profile {double height,slope;};
// Mellen periodic hill, millimetres. The two input coordinates use
// the same scale before the reflection about the centre of the valley.
struct Segment {
    double a,b,c,d;
    __host__ __device__ Profile eval(double t) const {
        return {a+t*(b+t*(c+t*d)),b+t*(2*c+3*t*d)};
    }
    __host__ __device__ double second(double t) const { return 2*c+6*t*d; }
};
__host__ __device__ Segment segment(int i) {
    constexpr Segment coefficients[]={
        {28,0,0.006775070969851,-0.0021245277758},
        {25.07355893131,0.9754803562315,-0.1016116352781,0.001889794677828},
        {25.79601052357,0.8206693007457,-0.09055370274339,0.001626510569859},
        {40.46435022819,-1.379581654948,0.01945884504128,-0.000207031893219},
        {17.92461334664,0.8743920332081,-0.05567361123058,0.0006277731764683},
        {56.39011190988,-2.010520359035,0.01644919857549,0.00002674976141766}
    };
    return coefficients[i];
}
constexpr double cap=.006775070969851/.0021245277758;
__host__ __device__ Profile hill(double s) {
    if(s<=cap) return {28.,0.};
    if(s>=54.) return {};
    int i=s<=9 ? 0 : s<=14 ? 1 : s<=20 ? 2 : s<=30 ? 3 : s<=40 ? 4 : 5;
    return segment(i).eval(s);
}
__host__ __device__ Profile lower(double x) {
    auto p=hill(252.*(x<.5 ? x : 1.-x));
    return {bed+p.height/252.,x<.5 ? p.slope : -p.slope};
}
// The triangles select octree leaves. The continuous profile defines
// all physical wall geometry and the BDIM kernel on the GPU.
#if __has_include(<ArborMesh3D.hpp>)
constexpr int proxyCopies=1;
#else
constexpr int proxyCopies=2;
#endif
__global__ void tessellate(int panels,double shift,double span,surface::TriangleD* wall) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int count=2*(panels+1);
    if(i>=count*proxyCopies) return;
    int face=(i%count)/2;
    // Older triangle-box tests can miss an entire row on a shared
    // face. Only bracket the refinement proxy, never the physical wall.
    double offset=proxyCopies==2 ? (i>=count ? 8. : -8.)*DBL_EPSILON : 0.;
    for(int j=0;j<3;j++) {
        bool roof=face==panels;
        double end=(j==2 || ((i&1)&&j==0)) ? 1. : 0.;
        double x=roof ? end : (face+end)/panels;
        auto p=wall[i].v[j];
        p[0]=x;
        p[1]=(roof ? top : lower(x).height)+shift+offset;
        p[2]=(j==1 || ((i&1) && j==2)) ? span : 0.;
    }
}
inline void refine(Forest& forest,int panels,double shift,double span) {
    int count=2*(panels+1)*proxyCopies;
    gpu::DeviceArray<surface::TriangleD> wall(count);
    tessellate<<<blocks(count),threads>>>(panels,shift,span,wall.data());
    gpu::check(cudaGetLastError(),"hill refinement surface");
    forest.update(std::span<const surface::TriangleD>{wall.data(),wall.size()});
}
struct Closest {
    double x,y,s,z,squared;
    __device__ void tryPoint(double t,double v) {
        double q=(x-t)*(x-t)+(y-v)*(y-v);
        if(q<squared) {squared=q;s=t;z=v;}
    }
    // Half the derivative of squared distance is a quintic on each
    // segment. Work in factored form to avoid expanding powers of x.
    __device__ double residual(Segment c,double t,int order) const {
        auto p=c.eval(t);
        double h=p.height-y,b=p.slope,u=c.second(t),v=6*c.d;
        if(order==0) return (t-x)+h*b;
        if(order==1) return 1+b*b+h*u;
        if(order==2) return 3*b*u+h*v;
        if(order==3) return 3*u*u+4*b*v;
        return 10*u*v;
    }
    __device__ void interval(Segment c,double lo,double hi) {
        if(lo>x+sqrt(squared) || hi<x-sqrt(squared)) return;
        double a=c.eval(lo).height,b=c.eval(hi).height;
        tryPoint(lo,a);
        tryPoint(hi,b);
        // The six pieces are monotone. A positive lower bound on
        // residual' reduces this to a single interval in the usual case.
        double range=fmax(fabs(a-y),fabs(b-y));
        double bend=fmax(fabs(c.second(lo)),fabs(c.second(hi)));
        double r[6],next[6];
        int n=0;
        for(int k=range*bend<.99 ? 0 : 4;k>=0;k--) {
            // Successive derivative roots partition the next lower
            // derivative into monotone pieces. Even roots need no split.
            int found=0;
            double l=lo,fl=residual(c,l,k);
            for(int j=0;j<=n;j++) {
                double u=j<n ? r[j] : hi,fu=residual(c,u,k);
                if((fl<0 && fu>0) || (fl>0 && fu<0)) {
                    double left=l,right=u;
                    for(int it=0;it<49;it++) {
                        double t=(left+right)*.5;
                        if((residual(c,t,k)<0)==(fl<0)) left=t;
                        else right=t;
                    }
                    double t=(left+right)*.5;
                    if(k==0) tryPoint(t,c.eval(t).height);
                    else next[found++]=t;
                }
                l=u;fl=fu;
            }
            n=found;
            for(int j=0;j<n;j++) r[j]=next[j];
        }
    }
};
__device__ Boundary<double> distance(Point point,double eps) {
    Boundary<double> b{};
    auto local=lower(point.x);
    double d=point.y-local.height;
    if(top-point.y<2*eps || point.y>(top+bed+H)*.5) {
        b.normal.y=-1.;
        return moments(b,top-point.y,eps);
    }
    // The maximum slope is below one. Outside this vertical strip the
    // lower wall has constant BDIM moments and no ghost contribution.
    if(fabs(d)>4*eps) return moments(b,d,eps);
    double x=fmin(point.x,1-point.x)*252.;
    Closest r{x,252.*(point.y-bed),0.,0.,1.e10};
    r.tryPoint(fmin(x,cap),28.);
    r.tryPoint(fmax(x,54.),0.);
    constexpr double cuts[]={cap,9.,14.,20.,30.,40.,54.};
    for(int j=0;j<6;j++) r.interval(segment(j),cuts[j],cuts[j+1]);
    // At the join with the flat crest the two one-sided normals differ.
    // A nonzero offset fixes the normal from the actual nearest point.
    double sign=point.x<=.5 ? 1. : -1.;
    double length=copysign(sqrt(r.squared),d);
    if(r.s==cap && length!=0.) {
        b.normal={sign*(x-r.s)/length,(r.y-r.z)/length,0};
    } else {
        double slope=sign*hill(r.s).slope;
        double a=1./sqrt(1.+slope*slope);
        b.normal={-slope*a,a,0};
    }
    return moments(b,length*(1./252.),eps);
}
__global__ void boundaryKernel(Grid g,const Frame* frame,double eps,Boundary<double>* b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.locations) return;
    int k=g.representative(i);
    auto point=g.cells[k/nodes].node(k%nodes);
    point.y-=frame->center.y.v-bed;
    auto q=distance(point,eps);
    for(int j=k;j>=0;j=g.next(j)) b[j]=q;
}
inline void boundary(Grid g,const Frame* frame,double eps,const int*,double,Boundary<double>* b) {
    boundaryKernel<<<blocks(g.locations),threads>>>(g,frame,eps,b);
}
template<bool turbulent=false>
__global__ void inlet(Grid g,double shift,Point* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    auto x=g.cells[k/nodes].node(k%nodes);
    auto p=lower(x.x);
    double a=top-p.height,t=(x.y-shift-p.height)/a;
    // Parabolic flux profile from a streamfunction of the normalized
    // height t. The initial state is independent of the reference data.
    double v=6*t*(1-t)*target/a;
    double factor=1.,w=0.;
    if constexpr(turbulent) {
        // A span-dependent multiplier preserves the 2D solenoidal
        // field. The additional span velocity is independent of z.
        double z=2*pi*x.z/g.span();
        factor=1.+.06*cos(3*z+.1)+.035*sin(5*z);
        w=.05*v*sin(8*pi*x.x+2*t)+.025*v*cos(14*pi*x.x-3*t);
    }
    u[k]=t<0.||t>1. ? Point{} : Point{factor*v,factor*(1-t)*v*p.slope,w};
}
inline void initial(Grid g,const Options& o,Point* u) {
    inlet<false><<<blocks(g.count*nodes),threads>>>(g,o.body.origin.y-bed,u);
}
} // namespace hill
