#pragma once
#include "hill_rate.cuh"
#include "three/wall_trace.cuh"
#include <arborflow/three/section.cuh>
#include <math_constants.h>

namespace hill {
constexpr int samples=576;
constexpr int periodicPoints=samples+2;
constexpr int methods=3;
struct Row {
    double x,height,slope,p,cf,ctop;
    double rates[4];
    double cp,grad,curvature,cfBalance,cfCompact;
};
__global__ void observe(TraceData<double> data,TraceMotion motion,double shift,const Drive* drive,
                        const Point* projected,Row* table,int slices=1) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/8;
    if(i>=samples*slices) return;
    double z0=slices==1 ? .4375 : (i/samples+.5)*data.grid.span()/slices;
    double x=double(i%samples)/samples;
    auto f=lower(x);
    double a=1./sqrt(1.+f.slope*f.slope);
    Point t{a,f.slope*a,0};
    motion.drive.x=drive->increment/motion.dt;
    Boundary<double> bot{},roof{};
    bot.normal={-f.slope*a,a,0};
    roof.normal={0,-1,0};
    Point b{},u{},foot{x,f.height+shift,z0};
    auto p=wall_trace::atFoot<true>(data,bot,foot,projected,motion,&b);
    auto q=wall_trace::atFoot<true>(data,roof,Point{x,top+shift,z0},projected,motion,&u);
    Row z{};
    z.x=x/H;
    z.height=(f.height-bed)/H;
    z.slope=f.slope;
    z.p=p.valid ? p.pressure : CUDART_NAN;
    z.cf=p.valid ? 2.*dot(t,b) : CUDART_NAN;
    z.ctop=q.valid ? 2.*u.x : CUDART_NAN;
    bool ok=true;
    for(int j=0;j<4;j++) {
        double d=data.epsilon+(data.gap+(j==3?2.:.5*j))/data.resolution;
        auto v=interpolate<double,true>(data.grid,data.resolution,projected,foot+bot.normal*d,data.support,ok);
        z.rates[j]=ok ? motion.nu.v*dot(t,v)/d : CUDART_NAN;
    }
    if(threadIdx.x%8==0) table[i]=z;
}
// Periodic weighted linear pressure fit on arclength. Keep the
// geometric spacing and pressure fields read-only for the whole launch.
__global__ void correct(Row* wall,int n,double first,const Drive* drive,double dt) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=samples) return;
    double dx=9./samples, width=9./n;
    auto slope=wall[i].slope;
    double j0=sqrt(1.+slope*slope);
    double s0=j0,s1=0.,s2=0.,p0=0.,p1=0.;
    for(int side=-1;side<=1;side+=2) {
        double s=0.,last=j0;
        for(int m=1;m<samples/2;m++) {
            int l=(i+samples+side*m)%samples;
            double q=wall[l].slope;
            double jac=sqrt(1.+q*q);
            s+=side*.5*dx*(last+jac);
            if(fabs(s)>3.*width) break;
            double p=wall[l].p-wall[i].p;
            double w=jac*exp(-s*s/(width*width));
            s0+=w;s1+=w*s;s2+=w*s*s;p0+=w*p;p1+=w*p*s;
            last=jac;
        }
    }
    double g=(p1*s0-s1*p0)/(s2*s0-s1*s1)-(drive->increment)*H/(dt*j0);
    double k=(wall[(i+1)%samples].slope-wall[(i+samples-1)%samples].slope)/(2*dx*j0*j0*j0);
    auto q=wall[i].rates;
    wall[i].grad=g;
    wall[i].curvature=k;
    wall[i].cp=2.*(wall[i].p-wall[0].p);
    wall[i].cfBalance=2.*wall_trace::momentumShear(q[0],q[2],q[3],first*width,width,g,k);
    wall[i].cfCompact=2.*wall_trace::momentumShear(q[0],q[1],q[2],first*width,.5*width,g,k);
}
// Include the periodic neighbour at each end for a possible zero
// exactly at the crest. Report only i=1..samples.
__global__ void section(const Row* wall,double* x,WallCoefficients<double>* line) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=periodicPoints) return;
    auto q=wall[(samples+i-1)%samples];
    x[i]=9.*(i-1)/samples;
    double cf[]={q.cf,q.cfBalance,q.cfCompact};
    for(int k=0;k<methods;k++)
        line[k*periodicPoints+i]={q.cp,cf[k],double(isfinite(q.cp)),double(isfinite(cf[k]))};
}
class Diagnostics {
    double shift;
    TraceMotion motion{};
    TraceData<double> trace{};
    gpu::DeviceArray<Frame> frame{1};
    gpu::DeviceArray<double> support,p,x{periodicPoints};
    gpu::DeviceArray<Crest> bulk{1};
    gpu::DeviceArray<Row> wall{samples};
    gpu::DeviceArray<WallCoefficients<double>> line{methods*periodicPoints};
    gpu::DeviceArray<FrictionZero<double>> zeros{methods*periodicPoints};
public:
    Diagnostics(Flow& flow,const Options& o) : shift(o.body.origin.y-bed) {
        auto g=flow.grid();
        int n=o.grid.roots<<(o.grid.level-1);
        double eps=o.kernelCells()/n;
        support.resizeDiscard(g.count);
        p.resizeDiscard(g.count*nodes);
        fluidSupport(g,eps,flow.boundary(),support.data());
        frame.fillBytes(0);
        motion={frame.data(),{},{},{},o.viscosity,o.dt,false,false,true,true,true};
        trace={g,n,eps,o.probeGap,p.data(),support.data(),nullptr};
    }
    void evaluate(Flow& flow,const Drive* drive) {
        flow.pressureField(p.data());
        observe<<<blocks(8*samples),threads>>>(trace,motion,shift,drive,flow.projected(),wall.data());
        int n=trace.resolution;
        correct<<<blocks(samples),threads>>>(wall.data(),n,trace.gap+trace.epsilon*n,drive,motion.dt);
        through<<<1,threads>>>(trace.grid,shift,flow.transportFlux(),bulk.data());
        section<<<blocks(periodicPoints),threads>>>(wall.data(),x.data(),line.data());
        gpu::check(cudaGetLastError(),"hill wall and fluid rate");
        for(int k=0;k<methods;k++)
            frictionZeros(line.data()+k*periodicPoints,x.data(),periodicPoints,zeros.data()+k*periodicPoints);
    }
    Crest flux() const { return bulk.download()[0]; }
    auto profile() const { return wall.download(); }
    auto crossings() const { return zeros.download(); }
};
} // namespace hill
