#include "hill_les.cuh"
#include "number.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

using namespace arborflow::three;
namespace {
struct Run {
    int roots=24,level=3,layers=2;
    int substeps=192,duration=9,window=9,rate=4;
    double re=10595;
    const char* history=nullptr;
    bool fit=false;
};
void run(const Run& r) {
    if(r.roots<2 || r.roots>256 || (r.roots&1) || r.level<2 || r.level>12 || r.layers<1 ||
       r.substeps<1 || r.duration<1 || r.window<1 || r.rate<1 || r.substeps%r.rate ||
       r.duration%r.window || r.duration>std::numeric_limits<int>::max()/r.substeps)
        throw std::invalid_argument("invalid mesh, duration or sample interval");
    int n=r.roots<<(r.level-1);
    if(!(r.re>0. && std::isfinite(r.re)) || 4./n>=hill::target || n>=3*hill::samples)
        throw std::invalid_argument("invalid Reynolds number or unresolved wall stencil");
    Options o;
    o.grid={r.roots,r.level,unsigned(r.layers),r.roots/2};
    o.body.origin.y=hill::bed;
    o.body.heave=0.;
    o.dt=hill::H/r.substeps;
    o.viscosity=hill::H/r.re;
    o.wale=.5;
    o.epsilonCells=.5;
    o.probeGap=1.;
    o.adaptEvery=0;
    o.stationaryBoundary=true;

    Forest forest(o.grid);
    hill::refine(forest,4*n,0.,o.grid.span());
    hill::FixedRate drive;
    Flow q(o,forest.mesh(),hill::disturbed,hill::boundary,std::ref(drive));
    auto g=q.grid();
    if(!g.mortarCount) throw std::runtime_error("expected local refinement");
    drive.setup(g,q.boundary());
    hill::Window stats(q,o);
    gpu::DeviceArray<hill::Layer> layers(r.fit ? hill::samples : 0);
    std::ofstream out,vel;
    if(r.history) {
        out.exceptions(std::ios::failbit|std::ios::badbit);
        vel.exceptions(std::ios::failbit|std::ios::badbit);
        out.open(r.history);
        vel.open(std::string(r.history)+".profiles");
        out<<"t,x,y,slope,p,cp,cf,top,grad,bulk,open_bulk,grad_s,k,cf_balance,cf_compact,r0,r1,r2,r3";
        if(r.fit)out<<",fit_roots,cf_fit,fit_source,fit_middle,observed_middle,fit_residual";
        out<<'\n'<<std::setprecision(14);
        vel<<"t,x,y,u,v,w,uu,vv,ww,uv\n"<<std::setprecision(14);
    }
    using Clock=std::chrono::steady_clock;
    double seconds=0.;
    std::cout<<std::setprecision(10)<<std::unitbuf<<"n="<<n<<" H/h="<<n*hill::H
             <<" span="<<g.span()/hill::H<<" Re="<<r.re<<" leaves="<<g.count<<" mortars="<<g.mortarCount
             <<" dt="<<o.dt<<" substeps="<<r.substeps<<" samples_per_window="<<r.window*r.rate<<'\n';
    for(int i=0;i<r.duration;i+=r.window) {
        auto start=Clock::now();
        for(int j=0;j<r.window*r.rate;j++) {
            q.advance(r.substeps/r.rate);
            stats.sample(q,drive.drive());
        }
        stats.finish(q,layers.data());
        gpu::check(cudaStreamSynchronize(nullptr),"hill statistics");
        seconds+=std::chrono::duration<double>(Clock::now()-start).count();
        auto h=q.report();
        auto bulk=stats.flux();
        double grad=stats.grad();
        int t=i+r.window;
        std::cout<<"step="<<h.step<<" t="<<t<<" sampled_ms="<<seconds*1.e3/h.step
                 <<" max="<<h.maxSpeed<<" bulk="<<bulk.total<<" open="<<bulk.fluid<<" g="<<grad
                 <<" it="<<double(h.pressure.iterations)/h.pressure.calls<<" failures="<<h.pressure.failures
                 <<" div="<<h.fluxDivergence<<" CFL="<<h.courant<<" D="<<h.diffusive
                 <<" sgs="<<h.subgridLoss<<" eddy="<<h.maxEddy<<'\n';
        if(!h.finite || h.pressure.failures || h.fluxDivergence>1.e-7 ||
           !std::isfinite(bulk.total+bulk.fluid+grad) || std::abs(bulk.total-1.)>1.e-7)
            throw std::runtime_error("invalid LES state or crest flow rate");
        auto wall=stats.walls();
        auto fits=layers.download();
        int invalid=0;
        for(int j=0;j<hill::samples;j++) {
            const auto& z=wall[j];
            if(!std::isfinite(z.cp+z.cf+z.ctop+z.cfCompact+z.cfBalance))
                throw std::runtime_error("invalid wall probe");
            if(r.fit && fits[j].roots!=1)++invalid;
            if(!r.history) continue;
            out<<t<<','<<z.x<<','<<z.height<<','<<z.slope<<','<<z.p<<','<<z.cp<<','<<z.cf<<','<<z.ctop
               <<','<<grad<<','<<bulk.total<<','<<bulk.fluid<<','<<z.grad<<','<<z.curvature
               <<','<<z.cfBalance<<','<<z.cfCompact;
            for(double v:z.rates) out<<','<<v;
            if(r.fit) {
                const auto& a=fits[j];
                out<<','<<a.roots<<','<<a.cf<<','<<a.source
                   <<','<<a.middle<<','<<a.observed<<','<<a.residual;
            }
            out<<'\n';
        }
        if(r.fit)std::cout<<"wall_fit_invalid="<<invalid<<" total="<<hill::samples<<'\n';
        for(auto a:stats.stationsMean()) {
            if(!std::isfinite(a.u+a.v+a.w+a.uu+a.vv+a.ww+a.uv))
                throw std::runtime_error("invalid velocity profile");
            if(!r.history) continue;
            vel<<t<<','<<a.x<<','<<a.y<<','<<a.u<<','<<a.v<<','<<a.w
               <<','<<a.uu<<','<<a.vv<<','<<a.ww<<','<<a.uv<<'\n';
        }
        if(r.history) { out.flush(); vel.flush(); }
    }
}
}
int main(int argc,char** argv) try {
    Run r;
    for(int i=1;i<argc;i++) {
        std::string_view flag=argv[i];
        if(flag=="--help") {
            std::cout<<"arborflow_hill_les [--roots R --level L --layers K --re Re]\n"
                       "                 [--substeps N --duration D --window W --sample-rate F --history FILE] [--wall-fit]\n"
                       "With --wall-fit check a signed two-height stress for each averaged window.\n"
                       "Time in H/Ub. F samples per unit time, N steps per unit time.\n"
                       "Write nonoverlapping window means to FILE and FILE.profiles.\n";
            return 0;
        }
        if(flag=="--wall-fit") {r.fit=true;continue;}
        if(++i>=argc) throw std::invalid_argument("missing value");
        if(flag=="--history") r.history=argv[i];
        else if(flag=="--roots") r.roots=cli::number<int>(argv[i]);
        else if(flag=="--level") r.level=cli::number<int>(argv[i]);
        else if(flag=="--layers") r.layers=cli::number<int>(argv[i]);
        else if(flag=="--re") r.re=cli::number<double>(argv[i]);
        else if(flag=="--substeps") r.substeps=cli::number<int>(argv[i]);
        else if(flag=="--duration") r.duration=cli::number<int>(argv[i]);
        else if(flag=="--window") r.window=cli::number<int>(argv[i]);
        else if(flag=="--sample-rate") r.rate=cli::number<int>(argv[i]);
        else throw std::invalid_argument("unknown hill LES option");
    }
    run(r);
} catch(const std::exception& e) {
    std::cerr<<"arborflow_hill_les: "<<e.what()<<'\n';
    return 1;
}
