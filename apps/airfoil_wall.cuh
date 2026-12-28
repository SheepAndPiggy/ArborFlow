#pragma once
#include "airfoil_corner.cuh"
#include "airfoil_contour.cuh"
#include "three/wall_trace.cuh"
#include <arborflow/three/section.cuh>
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

namespace aero {
struct Row {
    double side,x,y,p,cf,dx,dy,normal,slip;
    double grad,k,balance,compact,ratios[4];
    double tipCp,tipCf;
};
// Plane-mean pressure at the periodic upstream seam, using one span
// section of the translationally invariant solution.
__global__ void upstream(TraceData<double> data,double* ref,int samples) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=samples) return;
    bool ok=true;
    Point x{0.,(i+.5)/samples,0.};
    double p=interpolate<double>(data.grid,data.resolution,data.pressure,x,data.support,ok);
    ref[i]=ok?p:CUDART_NAN;
}
__global__ void mean(double* ref,int samples) {
    int k=threadIdx.x;
    __shared__ double work[threads];
    double sum=0.;
    for(int i=k;i<samples;i+=threads) sum+=ref[i];
    work[k]=sum;
    for(int s=threads/2;s;s/=2) {
        __syncthreads();
        if(k<s)work[k]+=work[k+s];
    }
    if(!k) ref[0]=work[0]/samples;
}

// Read the actual RT1 field on the wall, independently of ghost data.
__device__ Point evaluate(Grid g,const Point* flux,Point p) {
    unsigned m=g.roots<<(g.unitLevel-1);
    unsigned c=octree::findLeaf(g.codes,g.count,morton::encode(unsigned(m*p.x),unsigned(m*p.y),unsigned(m*p.z)));
    return evaluateQ2(flux+nodes*c,(p-g.cells[c].lo)*(1./g.cells[c].h));
}
__device__ double site(double j,int samples) { return sin(.5*pi*(j/samples)); }
__global__ void observe(TraceData<double> data,TraceMotion motion,double center,
                        const Point* projected,const Point* m,Row* wall,int samples) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/8;
    if(i>=2*samples) return;
    int j=i%samples;
    double side=i<samples ? 1. : -1.;
    double t=site(j+.5,samples),a=site(j,samples),b=site(j+1,samples);
    auto f=curve(t);
    double norm=1./sqrt(4*t*t+f.d*f.d);
    Point tangent{2*t*norm,side*f.d*norm,0.};
    Point foot{nose+chord*t*t,center+side*chord*f.y,0.};
    Boundary<double> w{};
    w.normal={-f.d*norm,side*2*t*norm,0.};
    Point force{};
    auto p=wall_trace::atFoot<true>(data,w,foot,projected,motion,&force);
    Row z{};
    z.x=t*t; z.y=side*f.y; z.side=side;
    z.dx=b*b-a*a; z.dy=side*(curve(b).y-curve(a).y);
    z.k=(2.*t*f.dd-2.*f.d)*norm*norm*norm;
    z.p=p.valid ? 2.*p.pressure : CUDART_NAN;
    z.cf=p.valid ? 2.*dot(tangent,force) : CUDART_NAN;
    bool ok=true;
    for(int q=0;q<4;q++) {
        double r=data.epsilon+(data.gap+(q==3?2.:.5*q))/data.resolution;
        auto v=interpolate<double,true>(data.grid,data.resolution,projected,foot+w.normal*r,data.support,ok);
        z.ratios[q]=ok?2.*motion.nu.v*dot(tangent,v)/r:CUDART_NAN;
    }
    if(threadIdx.x%8==0) {
        auto v=evaluate(data.grid,m,foot);
        z.normal=dot(v,w.normal);z.slip=dot(v,tangent);
        wall[i]=z;
    }
}
// Fit pressure separately on each side in arclength. Do not wrap
// the stencil around either the nose or the singular trailing edge.
__global__ void constrain(int n,double reach,Row* wall,int samples) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=2*samples)return;
    auto& z=wall[i];
    double area=hypot(z.dx,z.dy);
    double width=1./(n*chord);
    double a0=area,a1=0.,a2=0.,p0=0.,p1=0.;
    for(int side=-1;side<=1;side+=2) {
        double x=0.,last=area;
        for(int j=i+side;j>=0 && j<2*samples && j/samples==i/samples;j+=side) {
            double ds=hypot(wall[j].dx,wall[j].dy);
            x+=side*.5*(last+ds);
            if(fabs(x)>3*width)break;
            double w=ds*exp(-x*x/(width*width)),p=wall[j].p-z.p;
            a0+=w; a1+=w*x; a2+=w*x*x; p0+=w*p; p1+=w*p*x;
            last=ds;
        }
    }
    z.grad=(p1*a0-p0*a1)/(a2*a0-a1*a1);
    double r=reach*width;
    auto q=z.ratios;
    z.balance=wall_trace::momentumShear(q[0],q[2],q[3],r,width,z.grad,z.k);
    z.compact=wall_trace::momentumShear(q[0],q[1],q[2],r,.5*width,z.grad,z.k);
}
// The singular series is only local. Transition back to the compact
// momentum trace over the interval h < r < 2h. The apex is unsampled.
__global__ void combine(const corner::Fit* fit,int n,double scale,Row* wall,int samples) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=2*samples)return;
    auto& z=wall[i];
    z.tipCp=z.p;
    z.tipCf=z.compact;
    double ratio=.5*n*chord*hypot(1.-z.x,z.y);
    if(ratio>=1.)return;
    auto q=corner::atWall(*fit,z.side,ratio,scale);
    double w=fmin(1.,2.*(1.-ratio));
    w*=w*(3.-2.*w);
    z.tipCp+=w*(q.x-z.p);
    z.tipCf+=w*(q.y-z.compact);
}
struct Result {
    double cx,cy,cd,cl,leak;
    int missing;
    __device__ Result operator+(Result b) const {
        return {cx+b.cx,cy+b.cy,cd+b.cd,cl+b.cl,fmax(leak,b.leak),missing+b.missing};
    }
};

// One block per shear estimate. The arc-length increments are in
// chord units. Opposite outward normals change the sign of pressure.
__global__ void integrate(const Row* wall,Point freestream,Result* output,double* x,
                          WallCoefficients<double>* line,int samples) {
    Result r{};
    int m=blockIdx.x;
    for(int k=threadIdx.x;k<2*samples;k+=threads) {
        auto z=wall[k];
        if(!m && k<samples) x[k]=z.x;
        double cf=m==0 ? z.cf : m==1 ? z.balance : m==2 ? z.compact : z.tipCf;
        if(m==3)z.p=z.tipCp;
        bool valid=isfinite(z.p) && isfinite(cf) && isfinite(z.normal) && isfinite(z.slip);
        line[m*2*samples+k]={z.p,cf,double(valid),double(valid)};
        if(!valid) { ++r.missing;continue; }
        double a=z.side*z.p*z.dy+cf*z.dx;
        double b=-z.side*z.p*z.dx+cf*z.dy;
        r.cx+=a;r.cy+=b;
        r.cd+=freestream.x*a+freestream.y*b;
        r.cl+=freestream.x*b-freestream.y*a;
        r.leak=fmax(r.leak,fabs(z.normal));
    }
    using Sum=cub::BlockReduce<Result,threads>;
    __shared__ typename Sum::TempStorage buf;
    auto total=Sum(buf).Sum(r);
    if(!threadIdx.x) output[m]=total;
}

class Diagnostics {
    Point incoming;
    unsigned methods,samples;
    gpu::DeviceArray<corner::Site> sites;
    gpu::DeviceArray<Point> sample;
    gpu::DeviceArray<corner::Fit> fit;
    gpu::DeviceArray<contour::Check> partial;
    gpu::DeviceArray<contour::Flux> flux{1};
    gpu::DeviceArray<Result> totals{methods};
    gpu::DeviceArray<double> x{samples};
    gpu::DeviceArray<WallCoefficients<double>> line{2*methods*samples};
    gpu::DeviceArray<FrictionZero<double>> zeros{2*methods*samples};
    gpu::DeviceArray<Frame> frame{1};
    gpu::DeviceArray<double> ref{samples},p,support;
    gpu::DeviceArray<Row> wall{2*samples};
    TraceData<double> data{};
    TraceMotion motion{};
    double center;
public:
    Diagnostics(Flow& solver,const Options& o,bool tip,unsigned stations)
        :incoming(o.background),methods(tip?4:3),samples(stations) {
        int n=o.grid.roots<<(o.grid.level-1);
        center=o.body.origin.y;
        if(tip) {
            sites.resizeDiscard(corner::points);
            sample.resizeDiscard(corner::points);
            fit.resizeDiscard(1);
            corner::setup<<<blocks(corner::points),threads>>>(sites.data(),1./n,center);
            gpu::check(cudaGetLastError(),"airfoil tip rings");
        }
        auto g=solver.grid();
        partial.resizeDiscard(blocks(g.count));
        p.resizeDiscard(g.count*nodes);
        support.resizeDiscard(g.count);
        double eps=o.epsilonCells/n;
        fluidSupport(g,eps,solver.boundary(),support.data());
        frame.fillBytes(0);
        motion={frame.data(),{},{},{},o.viscosity,o.dt,false,false,true,true,true};
        data={g,n,eps,o.probeGap,p.data(),support.data(),nullptr,ref.data()};
    }
    void read(Flow& q) {
        q.pressureField(p.data());
        upstream<<<blocks(samples),threads>>>(data,ref.data(),samples);
        mean<<<1,threads>>>(ref.data(),samples);
        observe<<<blocks(16*samples),threads>>>(data,motion,center,q.projected(),q.transportFlux(),wall.data(),samples);
        contour::measure(data.grid,q.transportFlux(),center,partial.data(),flux.data());
        constrain<<<blocks(2*samples),threads>>>(data.resolution,data.gap+data.epsilon*data.resolution,wall.data(),samples);
        if(!fit.empty()) {
            double scale=.5*motion.nu.v*data.resolution;
            corner::collect<<<blocks(8*corner::points),threads>>>(data,sites.data(),q.projected(),scale,sample.data());
            corner::solve<<<1,64>>>(sites.data(),sample.data(),fit.data());
            combine<<<blocks(2*samples),threads>>>(fit.data(),data.resolution,scale,wall.data(),samples);
        }
        integrate<<<methods,threads>>>(wall.data(),incoming,totals.data(),x.data(),line.data(),samples);
        gpu::check(cudaGetLastError(),"airfoil wall measurements");
        for(unsigned i=0;i<2*methods;i++)
            frictionZeros(line.data()+i*samples,x.data(),samples,zeros.data()+i*samples);
    }
    auto wallFlux() const { return flux.download().at(0); }
    auto tipFit() const { return fit.download().at(0); }
    auto crossings() const { return zeros.download(); }
    auto result() const { return totals.download(); }
    auto rows() const { return wall.download(); }
};
} // namespace aero
