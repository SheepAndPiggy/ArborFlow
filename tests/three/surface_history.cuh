#pragma once
#include <arborflow/three/solver.cuh>
#include <DeviceArray.hpp>
#include <cub/block/block_reduce.cuh>
#include "check.hpp"
#include <cmath>
#include <iostream>
#include <limits>

namespace wall_history {
using namespace arborflow::three;
constexpr int group=128;

// Equal-area subtriangles. Row r has 2r+1 centroids. Keep the material
// addresses through changes in the Eulerian mesh and in the BVH bounds.
__global__ void address(int count,int m,int sides,SurfaceSite* sites) {
    int i=blockIdx.x*group+threadIdx.x;
    if(i>=count) return;
    int k=(i/sides)%(m*m),r=int(sqrt(double(k))),j=k-r*r;
    double f=(1+j%2)/3.;
    sites[i]={double(i/(sides*m*m)),(m-1-r+f)/m,(j/2+f)/m,i%sides ? -1. : 1.};
}
struct Change {
    double area,p2,tau2,dp2,dtau2,ddp2,ddtau2,maxDp,maxDtau;
    int missing;
    __device__ Change operator+(Change b) const {
        return {area+b.area,p2+b.p2,tau2+b.tau2,dp2+b.dp2,dtau2+b.dtau2,
                ddp2+b.ddp2,ddtau2+b.ddtau2,fmax(maxDp,b.maxDp),
                fmax(maxDtau,b.maxDtau),missing+b.missing};
    }
};
struct Row {
    int leaves,changes,iterations;
    bool valid;
    double time,divergence;
    Point force,pressure,viscous;
    Change delta;
};
__global__ void collect(const SurfaceSample<double>* data,int n,int perFace,
                        SurfaceView<double> wall,const Load* f,const Report* state,Row* rows) {
    int step=state->step;
    Change d{};
    for(int i=threadIdx.x;i<n;i+=group) {
        const auto& a=data[i+n*(step%3)];
        const auto& b=step>1 ? data[i+n*((step-1)%3)] : a;
        const auto& c=step>2 ? data[i+n*((step-2)%3)] : b;
        if(!a.valid || !a.shearValid) ++d.missing;
        // The number of points per face cancels from the normalized RMS.
        double w=wall.facets[i/perFace].area;
        double dp=a.pressure-b.pressure,ddp=dp-(b.pressure-c.pressure);
        auto dt=a.shear-b.shear,ddt=dt-(b.shear-c.shear);
        d.area+=w;
        d.p2+=w*a.pressure*a.pressure;
        d.tau2+=w*dot(a.shear,a.shear);
        d.dp2+=w*dp*dp;
        d.dtau2+=w*dot(dt,dt);
        d.ddp2+=w*ddp*ddp;
        d.ddtau2+=w*dot(ddt,ddt);
        d.maxDp=fmax(d.maxDp,fabs(dp));
        d.maxDtau=fmax(d.maxDtau,sqrt(dot(dt,dt)));
    }
    using Reduce=cub::BlockReduce<Change,group>;
    __shared__ typename Reduce::TempStorage buf;
    auto sum=Reduce(buf).Sum(d);
    if(!threadIdx.x) {
        bool ok=f->valid && wall.total->valid && state->finite && !state->pressure.failures &&
                state->fluxDivergence<1.e-7 && sum.area>0 && !sum.missing &&
                isfinite(sum.p2+sum.tau2+sum.dp2+sum.dtau2+sum.ddp2+sum.ddtau2);
        rows[step-1]={state->leaves,state->changes,state->pressure.iterations,ok,state->time,
                      state->fluxDivergence,value(f->force),wall.total->pressureForce,
                      wall.total->viscousForce,sum};
    }
}
inline void run(Flow& flow,int faces,bool sheet,int steps) {
    require(faces>0,"wall history needs triangles");
    int sides=sheet ? 2 : 1,m=int(std::ceil(std::sqrt(2048./faces)));
    int perFace=sides*m*m;
    require(faces<std::numeric_limits<int>::max()/3/perFace,"too many wall history samples");
    int n=faces*perFace;
    gpu::DeviceArray<SurfaceSite> sites(n);
    gpu::DeviceArray<SurfaceSample<double>> data(3*n);
    gpu::DeviceArray<Row> rows(steps);
    address<<<(n+group-1)/group,group>>>(n,m,sides,sites.data());
    gpu::check(cudaGetLastError(),"material history sites");
    flow.sampleLoad();
    for(int i=1;i<=steps;i++) {
        flow.advance(1);
        flow.sampleSurface(sites.data(),n,data.data()+n*(i%3));
        auto wall=flow.surfaceLoad();
        auto f=flow.sampleLoad();
        collect<<<1,group>>>(data.data(),n,perFace,wall,f,flow.observe(),rows.data());
        gpu::check(cudaGetLastError(),"material pressure and shear history");
    }
    std::cout<<"# sites="<<n<<" faces="<<faces<<" per_side="<<m*m<<'\n'
             <<"step,time,leaves,changes,iterations,div,fx,fy,fz,px,py,pz,vx,vy,vz,"
               "p,tau,dp,dtau,ddp,ddtau,max_dp,max_dtau\n";
    int i=0;
    for(auto& r:rows.download()) {
        require(r.valid,"invalid flow, force or wall history sample");
        auto d=r.delta;
        std::cout<<++i<<','<<r.time<<','<<r.leaves<<','<<r.changes<<','<<r.iterations<<','<<r.divergence;
        for(auto a:{r.force,r.pressure,r.viscous})
            std::cout<<','<<a.x<<','<<a.y<<','<<a.z;
        auto rms=[&](double x) { return std::sqrt(x/d.area); };
        double na=std::numeric_limits<double>::quiet_NaN();
        std::cout<<','<<rms(d.p2)<<','<<rms(d.tau2)<<','<<(i>1 ? rms(d.dp2) : na)
                 <<','<<(i>1 ? rms(d.dtau2) : na)<<','<<(i>2 ? rms(d.ddp2) : na)
                 <<','<<(i>2 ? rms(d.ddtau2) : na)<<','<<(i>1 ? d.maxDp : na)
                 <<','<<(i>1 ? d.maxDtau : na)<<'\n';
    }
}
} // namespace wall_history
