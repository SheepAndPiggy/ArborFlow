#pragma once
#include "hill_geometry.cuh"
#include "three/projection.cuh"
#include <cub/block/block_reduce.cuh>
#include <algorithm>
#include <cmath>

namespace hill {
// Projection is self-adjoint in M/w. Test a candidate against
// M/w P(w e_x) to obtain its post-projection flux before solving.
__global__ void response(int count,const double* w,Point* e) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) e[i]={w[i],0,0};
}
__global__ void scaleResponse(Grid g,const double* w,Point* z) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.count*nodes) return;
    double h=g.cells[i/nodes].h;
    z[i]=z[i]*(mass(i%nodes)*h*h*h/w[i]);
}
// The response to a unit drive is fixed. Reduce it just once, then
// read only the adjoint weights and the current BDIM stage each time.
template<bool unit>
__global__ void rates(int n,const Point* z,const double* mask,const Point* u,double* sums) {
    double p=0.;
    for(int i=blockIdx.x*threads+threadIdx.x;i<n;i+=gridDim.x*threads) {
        if constexpr(unit) p+=z[i].x*mask[i];
        else p+=dot(z[i],u[i]);
    }
    using Reduce=cub::BlockReduce<double,threads>;
    __shared__ typename Reduce::TempStorage tmp;
    double val=Reduce(tmp).Sum(p);
    if(!threadIdx.x) sums[blockIdx.x]=val;
}
struct Drive { double increment,unitRate; };
template<bool unit>
__global__ void reduceRate(int n,const double* sums,Drive* drive,double desired) {
    double a=0.;
    for(int i=threadIdx.x;i<n;i+=threads) a+=sums[i];
    using Reduce=cub::BlockReduce<double,threads>;
    __shared__ typename Reduce::TempStorage tmp;
    double val=Reduce(tmp).Sum(a);
    if(!threadIdx.x) {
        if constexpr(unit) *drive={0.,val};
        else drive->increment=(desired-val)/drive->unitRate;
    }
}
__global__ void adjust(int n,const Drive* drive,const double* mask,Point* dst) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<n) dst[k].x+=mask[k]*drive->increment;
}
class FixedRate {
    double desired=0.;
    gpu::DeviceArray<Point> z;
    gpu::DeviceArray<double> mask,sums;
    gpu::DeviceArray<Drive> state{1};

    template<bool unit> void reduce(const Point* candidate) {
        rates<unit><<<sums.size(),threads>>>(int(z.size()),z.data(),mask.data(),candidate,sums.data());
        reduceRate<unit><<<1,threads>>>(int(sums.size()),sums.data(),state.data(),desired);
        gpu::check(cudaGetLastError(),"hill mass flux");
    }
public:
    const Drive* drive() const { return state.data(); }
    void setup(Grid g,const Boundary<double>* wall) {
        desired=target*g.span();
        int n=nodes*g.count;
        gpu::DeviceArray<double> w(n);
        z.resizeDiscard(n);
        sums.resizeDiscard(std::min(blocks(n),512));
        mask.resizeDiscard(n);
        mobility<double>(g,wall,mask.data(),w.data(),nullptr);
        response<<<blocks(n),threads>>>(n,w.data(),z.data());
        Projection P;
        P.prepare(g,w.data());
        P.project(z.data());
        scaleResponse<<<blocks(n),threads>>>(g,w.data(),z.data());
        reduce<true>(nullptr);
        SolveStats stats;
        gpu::check(cudaMemcpy(&stats,P.stats(),sizeof(stats),cudaMemcpyDeviceToHost),"rate solve");
        auto r=state.download()[0];
        if(stats.failures || !(r.unitRate>0 && std::isfinite(r.unitRate))) throw std::runtime_error("unit flux response");
    }
    void operator()(const Options&,WallStage<double> stage) {
        int n=stage.grid.count*nodes;
        reduce<false>(stage.candidate);
        adjust<<<blocks(n),threads>>>(n,state.data(),mask.data(),stage.candidate);
        gpu::check(cudaGetLastError(),"uniform hill force");
    }
};
// Integrate the x=0 RT1 trace both over the periodic plane used by
// the constraint and over the actual open part of the hill throat.
// In y the RT1 trace is linear, so even cut intervals are exact.
struct Crest {
    double total,fluid;
    __device__ Crest operator+(Crest b) const { return {total+b.total,fluid+b.fluid}; }
};
__global__ void through(Grid g,double shift,const Point* flux,Crest* out) {
    Crest v{};
    for(int i=threadIdx.x;i<g.count;i+=threads) {
        auto c=g.cells[i];
        if(c.lo.x!=0) continue;
        auto a=plane(flux,i,0,0);
        double w=c.h*c.h/(target*g.span());
        v.total+=w*a.v[0];
        double lo=fmax(0.,(bed+shift+H-c.lo.y)/c.h),hi=fmin(1.,(top+shift-c.lo.y)/c.h);
        if(hi>lo) v.fluid+=w*(hi-lo)*(a.v[0]+rt3*(lo+hi-1.)*a.v[1]);
    }
    using Reduce=cub::BlockReduce<Crest,threads>;
    __shared__ typename Reduce::TempStorage temp;
    auto t=Reduce(temp).Sum(v);
    if(!threadIdx.x) *out=t;
}
} // namespace hill
