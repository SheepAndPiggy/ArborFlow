#include "airfoil_wall.cuh"
#include "number.hpp"
#include <chrono>
#include <climits>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace arborflow::three;
namespace {
struct Run {
    int roots=32,span=1,level=3,layers=3,stations=512;
    int substeps=1024,steps=256,every=256;
    double phase=.21,angle=6.,eps=.5,gap=1.;
    bool tip=false;
    const char* history=nullptr;
};

void run(const Run& r) {
    if(r.roots<2 || r.roots>256 || r.span<0 || r.span>r.roots || r.level<2 || r.level>12 ||
       r.layers<1 || r.substeps<1 || r.steps<1 || r.every<1 || r.steps%r.every)
        throw std::invalid_argument("invalid mesh, step count or reporting interval");
    int n=r.roots<<(r.level-1);
    if(!(r.eps>0. && r.gap>=1. && std::isfinite(r.phase+r.angle+r.eps+r.gap) &&
         (r.eps+r.gap+2)/n<aero::nose && 2*r.eps/n<=.94*aero::chord &&
         .06*aero::chord+(fabs(r.phase)+r.eps+r.gap+2)/n<.5))
        throw std::invalid_argument("airfoil or wall probes too close to periodic images");
    if(r.stations<2 || r.stations>(INT_MAX-threads)/16)
        throw std::invalid_argument("invalid number of wall stations");
    if(n*aero::chord*pi>=6.*r.stations)
        throw std::invalid_argument("increase --stations to resolve the pressure derivative");
    if(r.tip && (n<128 || r.eps!=.5 || r.gap!=1.))
        throw std::invalid_argument("tip fit needs >=32 cells/chord and default wall stencil");
    Options o;
    o.grid={r.roots,r.level,unsigned(r.layers),r.span};
    o.dt=aero::chord/r.substeps;
    o.adaptEvery=0;
    o.stationaryBoundary=true;
    o.epsilonCells=r.eps;
    o.probeGap=r.gap;
    o.body.origin.y=.5+r.phase/n;
    o.body.speed=o.body.heave=o.body.spin=o.body.stretch=0.;
    double angle=r.angle*pi/180.;
    o.background={cos(angle),sin(angle),0};
    o.viscosity=aero::chord/1000.;
    o.wale=0.; // laminar branch, prescribed uniform velocity before startup projection
    Forest mesh(o.grid);
    aero::refine(mesh,n,o.body.origin.y,o.grid.span());
    Flow q(o,mesh.mesh(),nullptr,aero::band);
    auto g=q.grid();
    if(!g.mortarCount) throw std::runtime_error("expected a locally refined airfoil");
    aero::Diagnostics diagnostics(q,o,r.tip,r.stations);

    std::ofstream file;
    if(r.history) {
        file.exceptions(std::ios::failbit|std::ios::badbit);
        file.open(r.history);
        file<<"t,side,x,y,cp,cf,dx,dy,normal,slip,k,grad,balance,compact";
        if(r.tip)file<<",tip_cp,tip_cf";
        file<<'\n'<<std::setprecision(14);
    }
    std::cout<<std::setprecision(10)<<std::unitbuf<<"n="<<n<<" span="<<g.span()
        <<" chord/h="<<n*aero::chord<<" leaves="<<g.count<<" mortars="<<g.mortarCount
        <<" dt="<<o.dt<<" eps="<<r.eps<<" gap="<<r.gap<<" stations="<<r.stations<<" phase="<<r.phase<<" angle_deg="<<r.angle<<'\n';
    using Clock=std::chrono::steady_clock;
    double seconds=0.;
    for(int s=0;s<r.steps;s+=r.every) {
        auto t0=Clock::now();
        q.advance(r.every);
        gpu::check(cudaStreamSynchronize(nullptr),"airfoil batch");
        seconds+=std::chrono::duration<double>(Clock::now()-t0).count();
        auto f=q.report();
        if(!f.finite || f.pressure.failures || f.fluxDivergence>1.e-7)
            throw std::runtime_error("invalid flow or pressure solve");
        diagnostics.read(q);
        auto total=diagnostics.result();
        auto wall=diagnostics.wallFlux();
        if(wall.bad || !(std::abs(wall.length-2.039099360003737)<1.e-9))
            throw std::runtime_error("incomplete or nonfinite airfoil flux integration");
        auto crossings=diagnostics.crossings();
        double t=double(f.step)/r.substeps;
        std::cout<<"step="<<f.step<<" t="<<t<<" advance_ms="<<seconds*1000./f.step
            <<" max="<<f.maxSpeed<<" div="<<f.fluxDivergence<<" CFL="<<f.courant<<" D="<<f.diffusive
            <<" it="<<double(f.pressure.iterations)/f.pressure.calls<<" failures="<<f.pressure.failures
            <<" max_normal="<<total[0].leak<<'\n';
        std::cout<<"segments="<<wall.segments<<" length="<<wall.length<<" net_normal="<<wall.net
                 <<" normal_rms="<<wall.rms<<" normal_peak="<<wall.peak
                 <<" slip_rms="<<wall.slipRms<<" slip_peak="<<wall.slipPeak<<'\n';
        if(r.tip) {
            auto fit=diagnostics.tipFit();
            if(fit.count!=aero::corner::usedSites || !std::isfinite(fit.residual))
                throw std::runtime_error("invalid tip fit");
            std::cout<<"tip_samples="<<fit.count<<" relative_residual="<<fit.residual<<'\n';
        }
        const char* names[]={"cf","balance","compact","tip"};
        for(size_t j=0;j<total.size();j++) {
            const auto& rj=total[j];
            if(rj.missing || !std::isfinite(rj.cd+rj.cl))
                throw std::runtime_error("missing or non-finite wall measurements");
            std::cout<<names[j]<<" cx="<<rj.cx<<" cy="<<rj.cy<<" cd="<<rj.cd<<" cl="<<rj.cl;
            for(int side=0;side<2;side++) {
                std::cout<<(side ? " lower=" : " upper=");
                for(int k=0;k<r.stations;k++) {
                    auto a=crossings[(j*2+side)*r.stations+k];
                    if(a.kind) std::cout<<(a.kind<0 ? "+-" : "-+")<<a.station<<',';
                }
            }
            std::cout<<'\n';
        }
        if(r.history) {
            for(auto z:diagnostics.rows()) {
                file<<t<<','<<z.side<<','<<z.x<<','<<z.y<<','<<z.p<<','<<z.cf<<','<<z.dx<<','<<z.dy
                    <<','<<z.normal<<','<<z.slip<<','<<z.k<<','<<z.grad<<','<<z.balance<<','<<z.compact;
                if(r.tip)file<<','<<z.tipCp<<','<<z.tipCf;
                file<<'\n';
            }
            file.flush();
        }
    }
}
}
int main(int argc,char**argv) try {
    Run r;
    for(int i=1;i<argc;i++) {
        std::string_view flag=argv[i];
        if(flag=="--help") {
            std::cout<<"arborflow_airfoil [--roots N --span-roots Z --level L --layers K]\n"
                       "                [--substeps N --steps K --report-every R --history FILE]\n"
                       "                [--angle DEG --phase-y P --epsilon-cells E --probe-gap G] [--tip-fit] [--stations K]\n"
                       "Use K cosine-spaced panels per side and K upstream samples (default 512).\n"
                       "With --tip-fit add a local Stokes fit to the wall diagnostics.\n"
                       "Periodic NACA 0012 array. Re_c=1000. N substeps per chord transit time.\n"
                       "The angle sets incident velocity. Span 0 selects the full cell.\n";
            return 0;
        }
        if(flag=="--tip-fit") { r.tip=true; continue; }
        if(++i>=argc) throw std::invalid_argument("missing value");
        if(flag=="--history") r.history=argv[i];
        else if(flag=="--roots") r.roots=cli::number<int>(argv[i]);
        else if(flag=="--stations") r.stations=cli::number<int>(argv[i]);
        else if(flag=="--span-roots") r.span=cli::number<int>(argv[i]);
        else if(flag=="--level") r.level=cli::number<int>(argv[i]);
        else if(flag=="--layers") r.layers=cli::number<int>(argv[i]);
        else if(flag=="--substeps") r.substeps=cli::number<int>(argv[i]);
        else if(flag=="--steps") r.steps=cli::number<int>(argv[i]);
        else if(flag=="--report-every") r.every=cli::number<int>(argv[i]);
        else if(flag=="--epsilon-cells") r.eps=cli::number<double>(argv[i]);
        else if(flag=="--angle") r.angle=cli::number<double>(argv[i]);
        else if(flag=="--phase-y") r.phase=cli::number<double>(argv[i]);
        else if(flag=="--probe-gap") r.gap=cli::number<double>(argv[i]);
        else throw std::invalid_argument("unknown airfoil option");
    }
    run(r);
} catch(const std::exception& e) {
    std::cerr<<"arborflow_airfoil: "<<e.what()<<'\n';
    return 1;
}
