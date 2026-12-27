#pragma once
#include "hill_wall.cuh"
#include "three/wall_layer.cuh"

namespace hill {
inline void disturbed(Grid g,const Options& o,Point* u) {
    inlet<true><<<blocks(g.count*nodes),threads>>>(g,o.body.origin.y-bed,u);
}
// Store spanwise averages within successive windows. Nonlinear
// velocities are multiplied before any averaging.
constexpr int heights=96,profiles=heights*8;
struct ProfileMean { double x,y,u,v,w,uu,vv,ww,uv; };
__global__ void stations(Grid g,int n,double shift,const Point* u,Point* sampled) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/8;
    if(i>=profiles*n) return;
    int k=i%profiles;
    double x=(k/heights==7 ? 8. : k/heights)*H;
    auto f=lower(x);
    double s=.5*(1.-cos(pi*(k%heights+.5)/heights));
    Point p{x,shift+f.height+(top-f.height)*s,(i/profiles+.5)*g.span()/n};
    bool ok=true;
    auto q=interpolate<double,true>(g,n,u,p,nullptr,ok);
    if(threadIdx.x%8==0) sampled[i]=ok ? q : Point{CUDART_NAN,0.,0.};
}
__global__ void profilesMean(int n,const Point* sampled,int count,ProfileMean* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=profiles)return;
    auto p=count==1 ? ProfileMean{} : out[i];
    p.x=i/heights==7 ? 8. : i/heights;
    auto f=lower(p.x*H);
    double s=.5*(1.-cos(pi*(i%heights+.5)/heights));
    p.y=(f.height-bed+(top-f.height)*s)/H;
    for(int j=i;j<profiles*n;j+=profiles) {
        auto v=sampled[j];
        p.u+=v.x;p.v+=v.y;p.w+=v.z;
        p.uu+=v.x*v.x;p.vv+=v.y*v.y;p.ww+=v.z*v.z;p.uv+=v.x*v.y;
    }
    out[i]=p;
}
__global__ void wallMean(int n,const Row* data,int count,Row* out,const Drive* drive,Drive* sum) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=samples)return;
    if(!i) *sum={(count==1 ? 0. : sum->increment)+drive->increment,drive->unitRate};
    auto p=count==1 ? Row{} : out[i];
    p.x=data[i].x;p.height=data[i].height;p.slope=data[i].slope;
    for(int j=i;j<n*samples;j+=samples) {
        p.p+=data[j].p;p.cf+=data[j].cf;p.ctop+=data[j].ctop;
        for(int k=0;k<4;k++)p.rates[k]+=data[j].rates[k];
    }
    out[i]=p;
}
__global__ void normalize(int count,int n,ProfileMean* velocity,Row* wall,Drive* drive) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    double r=1./(double(count)*n);
    if(!i)drive->increment/=count;
    if(i<samples) {
        auto& w=wall[i];
        w.p*=r;w.cf*=r;w.ctop*=r;
        for(int j=0;j<4;j++)w.rates[j]*=r;
    }
    if(i<profiles) {
        auto& a=velocity[i];
        a.u*=r;a.v*=r;a.w*=r;
        a.uu*=r;a.vv*=r;a.ww*=r;a.uv*=r;
    }
}
// Input and output in Ub, H units. The intermediate height is
// excluded from the fit and retained to assess the profile.
struct Layer {
    double cf,source,middle,observed,residual;
    std::int64_t roots;
};
__global__ void fitLayer(const Row* wall,double nu,double h,Layer* out) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=samples)return;
    const auto& r=wall[i];
    auto fit=wall_layer::estimate<double>({nu,h,r.curvature,r.grad,
                                         r.rates[0]*(.6*h/nu),r.rates[2]*(h/nu)});
    if(threadIdx.x%32==0)
        out[i]={2.*fit.shear,fit.acceleration,fit.middle,r.rates[1]*(.8*h/nu),fit.residual,fit.roots};
}

class Window {
    int n,count=0;
    double shift,dt;
    TraceMotion motion{};
    TraceData<double> trace{};
    gpu::DeviceArray<Frame> frame{1};
    gpu::DeviceArray<double> support,p;
    gpu::DeviceArray<Crest> bulk{1};
    gpu::DeviceArray<Row> wall{samples},raw;
    gpu::DeviceArray<Point> sampled;
    gpu::DeviceArray<ProfileMean> profile{profiles};
    gpu::DeviceArray<Drive> driver{1};
public:
    Window(Flow& q,const Options& o):n(o.grid.roots<<(o.grid.level-1)),shift(o.body.origin.y-bed),dt(o.dt) {
        auto g=q.grid();
        raw.resizeDiscard(n*samples);
        sampled.resizeDiscard(n*profiles);
        support.resizeDiscard(g.count);
        p.resizeDiscard(g.count*nodes);
        double eps=o.kernelCells()/n;
        fluidSupport(g,eps,q.boundary(),support.data());
        frame.fillBytes(0);
        motion={frame.data(),{},{},{},o.viscosity,o.dt,false,false,true,true,true};
        trace={g,n,eps,o.probeGap,p.data(),support.data(),nullptr};
    }
    void sample(Flow& q,const Drive* d) {
        ++count;
        q.pressureField(p.data());
        observe<<<blocks(n*samples*8),threads>>>(trace,motion,shift,d,q.projected(),raw.data(),n);
        wallMean<<<blocks(samples),threads>>>(n,raw.data(),count,wall.data(),d,driver.data());
        stations<<<blocks(n*profiles*8),threads>>>(trace.grid,n,shift,q.velocity(),sampled.data());
        profilesMean<<<blocks(profiles),threads>>>(n,sampled.data(),count,profile.data());
        gpu::check(cudaGetLastError(),"sample LES");
    }
    void finish(Flow& q,Layer* layer=nullptr) {
        if(!count) throw std::logic_error("empty hill sample window");
        normalize<<<blocks(profiles),threads>>>(count,n,profile.data(),wall.data(),driver.data());
        correct<<<blocks(samples),threads>>>(wall.data(),n,trace.gap+trace.epsilon*n,driver.data(),dt);
        if(layer) {
            if(trace.gap!=1. || fabs(trace.epsilon*n-.5)>1.e-12)
                throw std::invalid_argument("wall fit requires the default hill probes");
            fitLayer<<<blocks(samples*32),threads>>>(wall.data(),motion.nu.v/H,2.5/(H*n),layer);
        }
        through<<<1,threads>>>(trace.grid,shift,q.transportFlux(),bulk.data());
        gpu::check(cudaGetLastError(),"average LES");
        count=0;
    }
    Crest flux() const {return bulk.download()[0];}
    double grad() const {return driver.download()[0].increment*H/dt;}
    auto walls() const {return wall.download();}
    auto stationsMean() const {return profile.download();}
};
} // namespace hill
