#pragma once
#include "airfoil_geometry.cuh"
#include "three/sample.cuh"
#include <cub/block/block_reduce.cuh>

namespace aero::contour {
constexpr double highest=.54513667284094309;  // zero of curve(t).d
struct Check {
    double length,net,normal2,peak,tangent2,tangentPeak;
    int segments,bad;
    __device__ Check operator+(Check b) const {
        return {length+b.length,net+b.net,normal2+b.normal2,fmax(peak,b.peak),
                tangent2+b.tangent2,fmax(tangentPeak,b.tangentPeak),
                segments+b.segments,bad+b.bad};
    }
};
// Each half of the ordinate is monotone. Intersect its x and y
// parameter intervals within one leaf.
__device__ inline double2 clip(double left,double right,double low,double high,bool rising) {
    double a=rising ? left : fmax(left,highest);
    double b=rising ? fmin(right,highest) : right;
    if(b<=a)return {};
    double u=rising ? a : b,v=rising ? b : a;
    double lo=curve(u).y,hi=curve(v).y;
    if(hi<=low || lo>=high) return {};
    if(lo<low) u=bisect([&](double t){return curve(t).y-low;},u,v);
    if(hi>high) v=bisect([&](double t){return curve(t).y-high;},u,v);
    return rising ? double2{u,v} : double2{v,u};
}
// Sixteen interior Gauss points plus both one-sided endpoints for
// sampled maxima. Only the interior nodes contribute to the integrals.
__device__ inline void integrate(Check& r,const Point* field,Cell cell,double center,
                                 double side,double2 bounds,double span) {
    constexpr double2 rule[]={
        {.09501250983763744,.1894506104550685},{.2816035507792589,.1826034150449236},
        {.4580167776572274,.16915651939500254},{.6178762444026438,.14959598881657673},
        {.755404408355003,.12462897125553387},{.8656312023878318,.09515851168249278},
        {.9445750230732326,.06225352393864789},{.9894009349916499,.027152459411754096},
        {1.,0.}};
    if(bounds.y<=bounds.x)return;
    double mid=.5*(bounds.x+bounds.y),radius=.5*(bounds.y-bounds.x);
    r.segments++;
    #pragma unroll 1
    for(int j=0;j<18;j++) {
        auto q=rule[j/2];
        double t=mid+((j&1)?radius:-radius)*q.x;
        auto f=curve(t);
        double x=(nose+chord*t*t-cell.lo.x)/cell.h;
        double y=(center+side*chord*f.y-cell.lo.y)/cell.h;
        double ds=hypot(2*t,f.d);
        // RT1 has degree one in z for the two wall-normal components.
        // GLL3 integrates their squares and the span average exactly.
        #pragma unroll 1
        for(int k=0;k<3;k++) {
            auto u=evaluateQ2(field,Point{x,y,.5*k});
            double s=(2.*t*u.x+side*f.d*u.y)/ds;
            double n=(-f.d*u.x+side*2.*t*u.y)/ds;
            double w=radius*q.y*ds*weight(k)*cell.h/span;
            r.length+=w;
            r.net+=w*n;
            r.normal2+=w*n*n;
            r.tangent2+=w*s*s;
            r.peak=fmax(r.peak,fabs(n));
            r.tangentPeak=fmax(r.tangentPeak,fabs(s));
            r.bad+=!isfinite(n+s);
        }
    }
}
__global__ void sections(Grid g,const Point* field,double center,Check* partial) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    Check r{};
    if(c<g.count) {
        auto a=g.cells[c];
        // Recompute each grid line from its integer address. Neighbours
        // with non-dyadic root widths then use identical shared cuts.
        double n=double(g.roots<<(g.levels[c]-1));
        double x=nearbyint(a.lo.x*n),y=nearbyint(a.lo.y*n);
        double l=fmax(0.,(x/n-nose)/chord),h=fmin(1.,((x+1)/n-nose)/chord);
        double u=(y/n-center)/chord,v=((y+1)/n-center)/chord;
        if(l<h && u<.06 && v>-.06) {
            double t0=sqrt(l),t1=sqrt(h);
            #pragma unroll 1
            for(int j=0;j<4;j++) {
                double side=j<2?1.:-1.;
                auto interval=clip(t0,t1,j<2?u:-v,j<2?v:-u,j%2==0);
                integrate(r,field+c*nodes,a,center,side,interval,g.span());
            }
        }
    }
    using Reduce=cub::BlockReduce<Check,threads>;
    __shared__ typename Reduce::TempStorage tmp;
    auto z=Reduce(tmp).Sum(r);
    if(!threadIdx.x)partial[blockIdx.x]=z;
}
struct Flux {
    double length,net,rms,peak,slipRms,slipPeak;
    int segments,bad;
};
__global__ void finish(int n,const Check* partial,Flux* result) {
    Check r{};
    for(int i=threadIdx.x;i<n;i+=threads)r=r+partial[i];
    using Reduce=cub::BlockReduce<Check,threads>;
    __shared__ typename Reduce::TempStorage tmp;
    auto z=Reduce(tmp).Sum(r);
    if(!threadIdx.x) *result={z.length,z.net,sqrt(z.normal2/z.length),z.peak,
                             sqrt(z.tangent2/z.length),z.tangentPeak,z.segments,z.bad};
}
inline void measure(Grid g,const Point* field,double center,Check* work,Flux* result) {
    int count=blocks(g.count);
    sections<<<count,threads>>>(g,field,center,work);
    finish<<<1,threads>>>(count,work,result);
    gpu::check(cudaGetLastError(),"airfoil contour flux");
}
} // namespace aero::contour
