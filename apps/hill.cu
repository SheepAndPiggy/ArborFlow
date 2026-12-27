#include "hill_wall.cuh"
#include "number.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace diffibm::three;
namespace {
struct Run {
    int roots=12,level=3,layers=2,substeps=128,steps=16,every=16;
    double gap=1.,eps=1.,phase=0.;
    const char* history=nullptr;
};

void run(const Run& r) {
    if(r.roots<2 || r.roots>256 || r.level<2 || r.level>12 || r.layers<1 ||
       r.steps<1 || r.substeps<1 || r.every<1 || r.steps%r.every)
        throw std::invalid_argument("invalid mesh, step count or reporting interval");
    int n=r.roots<<(r.level-1);
    if(!(std::isfinite(r.eps+r.gap) && r.eps>0 && r.gap>=1 &&
         (2*r.eps+r.gap+2.)/n<hill::target && n<3*hill::samples))
        throw std::invalid_argument("insufficient space for fluid probes or insufficient wall sampling");

    double shift=r.phase/n;
    if(!(hill::bed+shift>2*r.eps/n && hill::top+shift<1.-2*r.eps/n))
        throw std::invalid_argument("shifted channel would overlap a periodic image");
    Options o;
    o.body.origin.y=hill::bed+shift;
    o.body.heave=0.;
    o.grid={r.roots,r.level,unsigned(r.layers)};
    o.dt=hill::H/r.substeps;
    o.viscosity=hill::H/100.;
    o.wale=0.; // Re_H=100 steady laminar branch
    o.epsilonCells=r.eps;
    o.probeGap=r.gap;
    o.adaptEvery=0;
    o.stationaryBoundary=true;
    Forest forest(o.grid);
    surface::SurfaceData shape;
    shape.build(hill::walls(n*4,shift),{},false);
    forest.update(shape.view());
    hill::FixedRate control;
    Flow flow(o,forest.mesh(),hill::initial,hill::boundary,std::ref(control));
    auto g=flow.grid();
    if(!g.mortarCount) throw std::runtime_error("expected a locally refined hill");
    control.setup(g,flow.boundary());
    hill::Diagnostics monitor(flow,o);
    std::ofstream file;
    if(r.history) {
        file.exceptions(std::ios::failbit|std::ios::badbit);
        file.open(r.history);
        file<<"t,x,y,slope,p,cp,cf,top,grad,bulk,open_bulk,grad_s,k,cf_balance,cf_compact\n"<<std::setprecision(14);
    }
    std::cout<<std::unitbuf<<std::setprecision(10)<<"n="<<n<<" H/dx="<<n*hill::H
             <<" leaves="<<g.count<<" mortars="<<g.mortarCount<<" dt="<<o.dt
             <<" substeps="<<r.substeps<<" eps="<<r.eps<<" phase_y="<<r.phase<<" gap="<<r.gap<<'\n';
    using Clock=std::chrono::steady_clock;
    double seconds=0.;
    for(int i=0;i<r.steps;i+=r.every) {
        auto start=Clock::now();
        flow.advance(r.every);
        gpu::check(cudaStreamSynchronize(nullptr),"hill batch");
        seconds+=std::chrono::duration<double>(Clock::now()-start).count();
        auto a=flow.report();
        monitor.evaluate(flow,control.drive());
        auto bulk=monitor.flux();
        auto wall=monitor.profile();
        auto crossings=monitor.crossings();
        hill::Drive drive;
        gpu::check(cudaMemcpy(&drive,control.drive(),sizeof(drive),cudaMemcpyDeviceToHost),"hill drive");
        double grad=drive.increment*hill::H/o.dt,t=a.step/double(r.substeps);
        std::cout<<"step="<<a.step<<" t="<<t<<" advance_ms="<<seconds*1000./a.step
                 <<" max="<<a.maxSpeed<<" bulk="<<bulk.total<<" open_bulk="<<bulk.fluid<<" g="<<grad
                 <<" it="<<double(a.pressure.iterations)/a.pressure.calls
                 <<" failures="<<a.pressure.failures<<" div="<<a.fluxDivergence
                 <<" CFL="<<a.courant<<" D="<<a.diffusive;
        if(!a.finite || a.pressure.failures || a.fluxDivergence>1.e-7 ||
           !std::isfinite(grad+bulk.total+bulk.fluid) || std::abs(bulk.total-1.)>1.e-7)
            throw std::runtime_error("invalid hill state or crest flow rate");
        for(auto& q:wall) {
            if(!std::isfinite(q.p+q.cp+q.cf+q.ctop+q.grad+q.cfBalance+q.cfCompact))
                throw std::runtime_error("missing or non-finite wall data");
            if(r.history)
                file<<t<<','<<q.x<<','<<q.height<<','<<q.slope<<','<<q.p<<','<<q.cp<<','<<q.cf
                    <<','<<q.ctop<<','<<grad<<','<<bulk.total<<','<<bulk.fluid<<','<<q.grad<<','<<q.curvature
                    <<','<<q.cfBalance<<','<<q.cfCompact<<'\n';
        }
        if(r.history) file.flush();
        const char* names[]={"cf","balance","compact"};
        for(int j=0;j<hill::methods;j++) {
            std::cout<<' '<<names[j]<<"_zeros=";
            for(int k=1;k<=hill::samples;k++) {
                auto a=crossings[j*hill::periodicPoints+k];
                if(a.kind) std::cout<<(a.kind<0 ? "S" : "R")<<a.station<<',';
            }
        }
        std::cout<<'\n';
    }
}
}
int main(int argc,char** argv) try {
    Run r;
    for(int i=1;i<argc;i++) {
        std::string_view flag=argv[i];
        if(flag=="--help") {
            std::cout<<"diffibm_hill [--roots N --level L --layers K] [--substeps N --steps K --report-every R]\n"
                       "              [--epsilon-cells E --probe-gap G --phase-y P --history FILE]\n"
                       "One time unit H/U_bulk contains N substeps. Re_H=100.\n";
            return 0;
        }
        if(++i>=argc) throw std::invalid_argument("missing value");
        if(flag=="--history") r.history=argv[i];
        else if(flag=="--roots") r.roots=cli::number<int>(argv[i]);
        else if(flag=="--level") r.level=cli::number<int>(argv[i]);
        else if(flag=="--layers") r.layers=cli::number<int>(argv[i]);
        else if(flag=="--substeps") r.substeps=cli::number<int>(argv[i]);
        else if(flag=="--steps") r.steps=cli::number<int>(argv[i]);
        else if(flag=="--report-every") r.every=cli::number<int>(argv[i]);
        else if(flag=="--epsilon-cells") r.eps=cli::number<double>(argv[i]);
        else if(flag=="--phase-y") r.phase=cli::number<double>(argv[i]);
        else if(flag=="--probe-gap") r.gap=cli::number<double>(argv[i]);
        else throw std::invalid_argument("unknown hill option");
    }
    run(r);
} catch(const std::exception& e) {
    std::cerr<<"diffibm_hill: "<<e.what()<<'\n';
    return 1;
}
