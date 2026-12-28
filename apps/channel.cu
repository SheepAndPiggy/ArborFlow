#include <arborflow/three/solver.cuh>
#include "three/forest.cuh"
#include "three/channel.cuh"
#include "number.hpp"
#include "channel_stress.cuh"
#include "channel_planes.cuh"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace arborflow::three;
using channel_model::Treatment;
namespace {
// Change Re_tau through nu only. Fixed driving keeps u_tau and the
// outer time independent of the Reynolds number.
constexpr double half=.25,ut=.05,referenceRe=182.088;
constexpr double drive=ut*ut/half;
// A disturbed sixth-power profile, inspired by ExaDG. Use periodic
// Fourier modes in place of rank-dependent random perturbations.
// The wall-normal disturbance is paired with a spanwise derivative of
// a streamfunction. The other two perturbations have zero divergence.
template<bool logStart>
__global__ void inflow(Grid g,double centre,double ret,Point* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    auto p=g.cells[k/nodes].node(k%nodes);
    double y=(p.y-.5)/half,x=2*pi*p.x,z=2*pi*p.z;
    double b=1-y*y*y*y*y*y;
    double a=1-y*y;
    if(fabs(y)>1.3) { u[k]={}; return; }
    double mean=b*(centre+2*sin(6*z)+sin(3*z+.55)+.5*cos(9*z+.27));
    if constexpr(logStart) {
        double d=1-fabs(y);
        mean=copysign(channel_model::velocityPlus(ret*fabs(d)),d)
            +b*(2*sin(6*z)+sin(3*z+.55)+.5*cos(9*z+.27));
    }
    Point v{mean,0,
            b*(1.8*sin(3*x)+.55*cos(4*x+.43))};
    for(int j=0;j<6;j++) {
        double phase=(j%4+1)*x+(j+2)*z+2.3*j;
        double hz=(j+2)*2*pi;
        double factor=.65*(1+.3*cos(1.6*j));
        v.y+=factor*a*a*cos(phase);
        v.z+=factor*4*y*a*sin(phase)/(half*hz);
    }
    u[k]=v*ut;
}
template<bool logStart>
void initial(Grid g,const Options& options,Point* u) {
    // A log-law increment just for the start-up estimate, not a wall
    // boundary condition. Do not initialize from the DNS being tested.
    double centre=18.3+std::log(ut*half/options.viscosity.v/referenceRe)/.41;
    inflow<logStart><<<blocks(g.count*nodes),threads>>>(g,centre,ut*half/options.viscosity.v,u);
}

struct Run {
    int roots=8,level=3,layers=2,steps=40,sample=5,report=20;
    double dt=.001,probeGap=2,ret=referenceRe;
    const char* history=nullptr;
    bool cache=true,logStart=false;
    Treatment wall=Treatment::None;
};
void run(const Run& r) {
    if(r.roots<2 || r.roots>128 || r.level<2 || r.level>7 || r.layers<1 ||
       r.steps<=0 || r.sample<=0 || r.report<=0 || r.steps%r.report || r.report%r.sample)
        throw std::invalid_argument("require complete sampling and report windows, positive size and layers");
    if(r.wall!=Treatment::None && !r.cache)
        throw std::invalid_argument("the channel stress model requires stationary wall metadata");
    int n=r.roots<<(r.level-1);
    if(n<24 || n%4) throw std::invalid_argument("require finest resolution >=24 and divisible by 4");
    if(!(r.ret>0) || !std::isfinite(r.ret)) throw std::invalid_argument("invalid friction Reynolds number");
    double ret=r.ret,nu=ut*half/ret;
    Options o;
    o.grid={r.roots,r.level,unsigned(r.layers)};
    o.dt=r.dt;
    o.probeGap=r.probeGap;
    o.viscosity=nu;
    o.drive.x=drive;
    o.adaptEvery=0;
    o.stationaryBoundary=r.cache;
    Forest forest(o.grid);
    surface::SurfaceData shape;
    shape.build(channelPlates(),{},false);
    forest.update(shape.view());
    channel_model::PlaneStress<double> model;
    WallLauncher<double> closure;
    if(r.wall!=Treatment::None) closure=std::ref(model);
    Flow flow(o,forest.mesh(),r.logStart ? initial<true> : initial<false>,
              stationaryPlates<double>,closure,model.reconstruction(r.wall));
    if(r.wall==Treatment::Stress || r.wall==Treatment::Enriched)
        model.setup(flow.grid(),n,r.wall==Treatment::Enriched);
    auto g=flow.grid();
    if(!g.mortarCount) throw std::runtime_error("expected a locally refined mesh");
    int bins=n/2+1;
    gpu::DeviceArray<channel_model::Moments> sums(bins);
    gpu::DeviceArray<channel_model::Peak> peaks(std::min(blocks(g.count*nodes),512)+1);
    std::ofstream file;
    if(r.history) {
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(r.history);
        file<<"step,t,t_outer,leaves,n,samples,y_delta,y_plus,u,v,w,uu,vv,ww,uv,load_ratio,bulk_plus,sgs,flux_div,"
              "whole_fluid_volume,div_l1,speed_l1,normal_jump_l1,normal_mean_l1,viscous_xy,sgs_xy\n";
        file<<std::setprecision(15);
    }
    flow.sampleLoad();
    std::cout<<std::unitbuf<<std::setprecision(10)<<"Re_tau="<<ret<<" nu="<<nu<<" drive="<<drive
             <<" first_y_plus="<<ret/(2*n*half)<<" leaves="<<g.count<<" mortars="<<g.mortarCount
             <<" probe_gap="<<r.probeGap<<" cache="<<r.cache<<" wall_model="<<(r.wall!=Treatment::None)
             <<" enriched="<<(r.wall==Treatment::Enriched)<<" nonequilibrium="<<(r.wall==Treatment::NonEquilibrium)<<" profile="<<usesProfile(r.wall)<<" gradient="<<usesGradient(r.wall)
             <<" spalding_start="<<r.logStart<<" dt="<<r.dt<<'\n';
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    for(int window=0;window<r.steps/r.report;window++) {
        sums.fillBytes(0);
        for(int j=0;j<r.report/r.sample;j++) {
            flow.advance(r.sample);
            auto stress=flow.stressField();
            channel_model::planes<<<blocks(g.count),threads>>>(g,flow.velocity(),stress,n,ut,nu,sums.data());
        }
        channel_model::normalize<<<blocks(bins),threads>>>(bins,sums.data());
        gpu::check(cudaGetLastError(),"LES statistics");
        Load load;
        gpu::check(cudaMemcpy(&load,flow.sampleLoad(),sizeof(load),cudaMemcpyDeviceToHost),"channel load");
        auto a=flow.report();
        auto high=channel_model::peak(g,flow.velocity(),flow.projected(),flow.transportFlux(),n,peaks);
        auto profile=sums.download();
        double drag=load.force.x.v/(2*ut*ut),bulk=load.fluidMomentum.x.v/(2*half*ut);
        auto elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        double outer=a.time*ut/half;
        std::cout<<"step="<<a.step<<" t_outer="<<outer<<" bulk_plus="<<bulk<<" centre="<<profile.back().u
                 <<" load_ratio="<<drag<<" sgs="<<a.subgridLoss<<" max="<<a.maxSpeed
                 <<" peak_dh="<<high.dh<<" peak_trace="<<high.layer
                 <<" ghost="<<sqrt(high.ghost)<<" first="<<sqrt(high.first)<<" outer="<<sqrt(high.outer)
                 <<" at_peak_U="<<sqrt(high.projection)<<" at_peak_M="<<sqrt(high.flux)
                 <<" fluid_cells_volume="<<a.wholeFluidVolume<<" CFL="<<a.courant<<" flux_div="<<a.fluxDivergence<<" failures="<<a.pressure.failures
                 <<" it="<<double(a.pressure.iterations)/a.pressure.calls<<" ms="<<elapsed/a.step<<'\n';
        if(!(std::abs(std::sqrt(high.maximum)-a.maxSpeed)<1.e-10))
            throw std::runtime_error("inconsistent velocity peak or nonfinite field");
        if(!load.valid || !a.finite || a.pressure.failures || a.fluxDivergence>1e-7 ||
           a.maxSpeed>4 || a.subgridLoss<=0) throw std::runtime_error("invalid channel trajectory");
        if(std::abs(a.wholeFluidVolume-2*half)>1.e-10)
            throw std::runtime_error("aligned channel cells do not cover the fluid volume");
        for(int i=0;i<bins;i++) {
            auto m=profile[i];
            int samples=r.report/r.sample;
            int sides=(i==bins-1 ? 1 : 2);
            if(!std::isfinite(m.u+m.v+m.w+m.uu+m.vv+m.ww+m.uv+m.viscous+m.sgs) ||
               std::abs(m.area/(sides*samples)-1)>1e-8)
                throw std::runtime_error("invalid plane quadrature");
            double y=double(i)/(bins-1);
            if(r.history) file<<a.step<<','<<a.time<<','<<outer<<','<<g.count<<','<<n<<','<<samples
                <<','<<y<<','<<ret*y<<','<<m.u<<','<<m.v<<','<<m.w
                <<','<<m.uu<<','<<m.vv<<','<<m.ww<<','<<m.uv<<','<<drag<<','<<bulk
                <<','<<a.subgridLoss<<','<<a.fluxDivergence<<','<<a.wholeFluidVolume
                <<','<<a.divergenceL1<<','<<a.speedL1<<','<<a.normalJumpL1<<','<<a.normalMeanL1
                <<','<<m.viscous<<','<<m.sgs<<'\n';
        }
        if(r.history) file.flush();
    }
}
}

int main(int argc,char** argv) try {
    Run r;
    bool gapSet=false;
    for(int i=1;i<argc;i++) {
        std::string_view k=argv[i];
        if(k=="--help") {
            std::cout<<"arborflow_channel [--roots N --level L --layers K --dt DT --steps K]\n"
                       "  [--sample-every S --report-every R --re-tau RE --spalding-initial --history FILE --no-cache]\n"
                       "  [--wall-model | --wall-enriched | --wall-nonequilibrium] [--wall-profile] [--wall-gradient] [--probe-gap H]\n"
                       "  The default probe gap is 1 with --wall-gradient and 2 otherwise.\n";
            return 0;
        }
        if(k=="--wall-enriched" || k=="--wall-nonequilibrium") {
            if(r.wall!=Treatment::None) throw std::invalid_argument("conflicting wall treatments");
            r.wall=k=="--wall-nonequilibrium" ? Treatment::NonEquilibrium : Treatment::Enriched;
            continue;
        }
        if((r.wall==Treatment::Enriched || r.wall==Treatment::NonEquilibrium) && (k=="--wall-model" || k=="--wall-profile" || k=="--wall-gradient"))
            throw std::invalid_argument("conflicting wall treatments");
        if(k=="--wall-profile" || k=="--wall-gradient") {
            bool profile=usesProfile(r.wall) || k=="--wall-profile";
            bool gradient=usesGradient(r.wall) || k=="--wall-gradient";
            r.wall=profile && gradient ? Treatment::ProfileGradient :
                   profile ? Treatment::Profile : Treatment::Gradient;
            continue;
        }
        if(k=="--wall-model") {
            if(r.wall==Treatment::None) r.wall=Treatment::Stress;
            continue;
        }
        if(k=="--no-cache") { r.cache=false; continue; }
        if(k=="--spalding-initial") { r.logStart=true; continue; }
        if(++i==argc) throw std::invalid_argument("missing argument");
        if(k=="--history") r.history=argv[i];
        else if(k=="--re-tau") r.ret=cli::number<double>(argv[i]);
        else if(k=="--dt") r.dt=cli::number<double>(argv[i]);
        else if(k=="--probe-gap") { r.probeGap=cli::number<double>(argv[i]); gapSet=true; }
        else if(k=="--roots") r.roots=cli::number<int>(argv[i]);
        else if(k=="--level") r.level=cli::number<int>(argv[i]);
        else if(k=="--layers") r.layers=cli::number<int>(argv[i]);
        else if(k=="--steps") r.steps=cli::number<int>(argv[i]);
        else if(k=="--sample-every") r.sample=cli::number<int>(argv[i]);
        else if(k=="--report-every") r.report=cli::number<int>(argv[i]);
        else throw std::invalid_argument("unknown argument, see --help");
    }
    if(usesGradient(r.wall) && !gapSet) r.probeGap=1;
    run(r);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"ArborFlow channel: "<<e.what()<<'\n';
    return 1;
}
