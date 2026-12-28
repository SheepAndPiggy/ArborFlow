#include "periodic.cuh"
#include "number.hpp"
#include <DeviceArray.hpp>
#include <arborflow/three/surface_input.hpp>
#include <filesystem>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace {
using namespace arborflow::three;
using Clock=std::chrono::steady_clock;
using benchmark_case::wave;
using benchmark_case::periodic;

using cli::number;

struct Run {
    Options cfg;
    std::string_view problem="body",seed="none";
    int steps=10,interval=0;
    const char* file=nullptr;
    const char* surface=nullptr;
    const char* mode=nullptr;
    const char* vtu=nullptr;
    const char* wallVtu=nullptr;
};
template<class T> Load load(Solver<T>& solver) {
    Load out;
    gpu::check(cudaMemcpy(&out,solver.sampleLoad(),sizeof(out),cudaMemcpyDeviceToHost),"3D load");
    return out;
}
void write(std::ostream& os,Report a,const Load& l) {
    os<<std::setprecision(15)<<a.step<<','<<a.time<<','<<a.time*wave<<','<<a.leaves<<','<<a.mortars
      <<','<<a.changes<<','<<a.minH<<','<<a.maxH<<','<<a.volume<<','<<a.energy.v<<','<<a.energy.d
      <<','<<a.weakDivergence<<','<<a.fluxDivergence<<','<<a.fluidDivergence
      <<','<<a.molecularLoss<<','<<a.subgridLoss<<','<<a.momentumPower
      <<','<<a.maxEddy<<','<<a.maxSpeed<<','<<a.courant<<','<<a.diffusive
      <<','<<a.solidSlip<<','<<a.bandSlip<<','<<a.pressure.calls<<','<<a.pressure.iterations
      <<','<<a.pressure.maximum<<','<<a.pressure.failures<<','<<a.finite
      <<','<<l.force.x.v<<','<<l.force.y.v<<','<<l.force.z.v
      <<','<<l.force.x.d<<','<<l.force.y.d<<','<<l.force.z.d<<','<<l.interval<<','<<l.valid
      <<','<<a.upwindLoss<<','<<a.jumpLoss<<','<<a.gradDivLoss<<','<<a.normalLoss
      <<','<<a.budgetError<<','<<a.budgetValid<<','
      <<a.wholeFluidVolume<<','<<a.divergenceL1<<','<<a.speedL1<<','
      <<a.normalJumpL1<<','<<a.normalMeanL1<<'\n';
}
void check(Report a) {
    if(a.budgetValid && std::abs(a.budgetError)>1e-9*(1+std::abs(a.momentumPower)))
        throw std::runtime_error("DG energy budget did not close");
    if(!a.finite || a.pressure.failures || a.weakDivergence>1e-6 || a.fluxDivergence>1e-6)
        throw std::runtime_error("invalid trajectory, check time step, pressure and wall resolution");
}
template<class T> void run(const Run& r) {
    auto start=Clock::now();
    InitialLauncher<T> initial=nullptr;
    if(r.problem=="tgv") initial=periodic<T,true>;
    if(r.problem=="abc") initial=periodic<T,false>;
    std::unique_ptr<Solver<T>> instance;
    if(r.surface) {
        auto input=readSurface(r.surface,r.mode);
        instance=std::make_unique<Solver<T>>(r.cfg,input.wall,initial,input.mode);
    } else instance=std::make_unique<Solver<T>>(r.cfg,initial);
    auto& solver=*instance;
    Report a=solver.report();
    Load l=load(solver);
    double setup=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    std::ofstream f;
    if(r.file) {
        f.exceptions(std::ios::badbit|std::ios::failbit);
        f.open(r.file);
        f<<"step,t,t_star,leaves,mortars,changes,h_min,h_max,volume,energy,d_energy,weak_div,flux_div,fluid_div,"
           "molecular,sgs,rhs_power,max_eddy,max_speed,cfl,diffusive,solid_slip,band_slip,"
           "pcg_calls,pcg_iterations,pcg_max,pcg_failures,finite,"
           "fx,fy,fz,d_fx,d_fy,d_fz,load_dt,load_valid,upwind,jump,grad_div,normal,budget_error,budget_valid,"
           "whole_fluid_volume,div_l1,speed_l1,normal_jump_l1,normal_mean_l1\n";
        write(f,a,l);
    }
    check(a);
    std::cout<<std::setprecision(10)<<"case="<<r.problem<<" seed="<<r.seed<<" E0="<<a.energy.v
             <<" leaves0="<<a.leaves<<" setup_ms="<<setup<<'\n';
    if(r.cfg.commutingTransfer) std::cout<<"commuting_transfer=1\n";
    if(r.cfg.membrane) {
        double eps=r.cfg.kernelCells()/(r.cfg.grid.roots<<(r.cfg.grid.level-1));
        std::cout<<"membrane epsilon="<<eps<<" numerical_halfwidth="<<membraneOffset(eps)
                 <<" physical_mid_surface="<<r.cfg.membraneShift<<" match_moment="<<r.cfg.membraneMoment<<'\n';
    }
    double advance=0;
    while(a.step<r.steps) {
        int batch=std::min(r.interval>0 ? r.interval : r.steps,r.steps-a.step);
        auto time=Clock::now();
        solver.advance(batch);
        gpu::check(cudaDeviceSynchronize(),"LES advance");
        advance+=std::chrono::duration<double,std::milli>(Clock::now()-time).count();
        a=solver.report();
        l=load(solver);
        if(r.file) { write(f,a,l); f.flush(); }
        std::cout<<"step="<<a.step<<" time="<<a.time<<" leaves="<<a.leaves<<" mortars="<<a.mortars
                 <<" changes="<<a.changes<<" h="<<a.minH<<".."<<a.maxH
                 <<" E="<<a.energy.v<<" dE="<<a.energy.d<<" volume="<<a.volume
                 <<" weak="<<a.weakDivergence<<" flux_div="<<a.fluxDivergence
                 <<" fluid_div="<<a.fluidDivergence<<" max_speed="<<a.maxSpeed
                 <<" CFL="<<a.courant<<" diffusive="<<a.diffusive
                 <<" sgs="<<a.subgridLoss<<" molecular="<<a.molecularLoss
                 <<" max_eddy="<<a.maxEddy<<" solid_slip="<<a.solidSlip<<" band_slip="<<a.bandSlip
                 <<" Fx="<<l.force.x.v<<" Fy="<<l.force.y.v<<" Fz="<<l.force.z.v
                 <<" pcg_max="<<a.pressure.maximum<<" fails="<<a.pressure.failures
                 <<" avg_step_ms="<<advance/a.step<<std::endl;
        check(a);
        if(!l.valid) throw std::runtime_error("invalid load interval or momentum");
    }
    if(r.wallVtu) {
        auto t=Clock::now();
        solver.writeSurfaceVtu(r.wallVtu);
        std::cout<<"wall_vtu_ms="<<std::chrono::duration<double,std::milli>(Clock::now()-t).count()
                 <<" bytes="<<std::filesystem::file_size(r.wallVtu)<<'\n';
    }
    if(r.vtu) {
        auto t=Clock::now();
        solver.writeVtu(r.vtu);
        std::cout<<"vtu_ms="<<std::chrono::duration<double,std::milli>(Clock::now()-t).count()
                 <<" bytes="<<std::filesystem::file_size(r.vtu)<<'\n';
    }
}
}
int main(int argc,char** argv) try {
    Run r;
    auto& o=r.cfg;
    bool viscositySet=false,meshSet=false,bendSet=false,stretchSet=false;
    for(int i=1;i<argc;i++) {
        std::string_view k=argv[i];
        if(k=="--help") {
            std::cout<<"arborflow_les [--case body|tgv|abc] [--roots N] [--level L] [--layers K] [--adapt-every K] [--wake-tol U] [--commuting-transfer] [--smooth-upwind] [--smooth-solid] [--probe-gap H]\n"
                       "  [--steps K] [--dt DT] [--nu NU] [--wale Cw] [--report-every K] [--history FILE] [--vtu FINAL.vtu] [--wall-vtu BODY.vtu]\n"
                       "  [--radius R] [--speed U] [--spin W] [--heave H] [--stretch A] [--background U]\n"
                       "  [--surface WALL.stl|WALL.vtu] [--periodic-surface] [--wall-band] [--membrane|--membrane-shift|--membrane-moment] [--pivot X Y Z] [--drive GX]\n"
                       "  [--bend-mode FILE.disp --bend AMPLITUDE]\n"
                       "  [--seed none|radius|speed|spin|heave|stretch|bend|nu|wale|drive] [--no-wall-reconstruction]\n";
            return 0;
        }
        if(k=="--smooth-solid") { o.smoothSolid=true; continue; }
        if(k=="--smooth-upwind") { o.smoothUpwind=true; continue; }
        if(k=="--commuting-transfer") { o.commutingTransfer=true; continue; }
        if(k=="--wall-band") { o.wallBand=true; continue; }
        if(k=="--membrane") { o.membrane=true; continue; }
        if(k=="--membrane-shift") { o.membrane=o.membraneShift=true; continue; }
        if(k=="--membrane-moment") { o.membrane=o.membraneShift=o.membraneMoment=true; continue; }
        if(k=="--periodic-surface") { o.periodicSurface=true; continue; }
        if(k=="--no-wall-reconstruction") { o.wallReconstruction=false; continue; }
        if(++i==argc) throw std::invalid_argument("missing argument");
        auto text=argv[i];
        if(k=="--case") r.problem=text;
        else if(k=="--surface") r.surface=text;
        else if(k=="--bend-mode") r.mode=text;
        else if(k=="--bend") { o.body.bend=number<double>(text); bendSet=true; }
        else if(k=="--pivot") {
            if(i+2>=argc) throw std::invalid_argument("--pivot requires three coordinates");
            o.body.origin.x=number<double>(text);
            o.body.origin.y=number<double>(argv[++i]);
            o.body.origin.z=number<double>(argv[++i]);
        }
        else if(k=="--steps") r.steps=number<int>(text);
        else if(k=="--dt") o.dt=number<double>(text);
        else if(k=="--roots") o.grid.roots=number<int>(text);
        else if(k=="--level") o.grid.level=number<int>(text);
        else if(k=="--wake-tol") o.wakeTolerance=number<double>(text);
        else if(k=="--probe-gap") o.probeGap=number<double>(text);
        else if(k=="--layers") o.grid.layers=number<unsigned>(text);
        else if(k=="--adapt-every") { o.adaptEvery=number<int>(text); meshSet=true; }
        else if(k=="--nu") { o.viscosity=number<double>(text); viscositySet=true; }
        else if(k=="--wale") o.wale=number<double>(text);
        else if(k=="--radius") o.body.radius=number<double>(text);
        else if(k=="--speed") o.body.speed=number<double>(text);
        else if(k=="--spin") o.body.spin=number<double>(text);
        else if(k=="--heave") o.body.heave=number<double>(text);
        else if(k=="--stretch") { o.body.stretch=number<double>(text); stretchSet=true; }
        else if(k=="--background") o.background.x=number<double>(text);
        else if(k=="--drive") o.drive.x=number<double>(text);
        else if(k=="--vtu") r.vtu=text;
        else if(k=="--wall-vtu") r.wallVtu=text;
        else if(k=="--history") r.file=text;
        else if(k=="--report-every") r.interval=number<int>(text);
        else if(k=="--seed") r.seed=text;
        else throw std::invalid_argument("unknown argument, see --help");
    }
    if(o.membrane && !r.surface) throw std::invalid_argument("--membrane requires --surface");
    if(o.periodicSurface && !r.surface) throw std::invalid_argument("--periodic-surface requires --surface");
    if(o.membrane && !stretchSet) o.body.stretch=0;
    if(r.wallVtu && !r.surface) throw std::invalid_argument("--wall-vtu requires --surface");
    const char* paths[]={r.vtu,r.wallVtu,r.file,r.surface,r.mode};
    for(int i=0;i<3;i++) for(int j=i+1;j<5;j++) {
        if(!paths[i] || !paths[j]) continue;
        namespace fs=std::filesystem;
        if(fs::weakly_canonical(paths[i])==fs::weakly_canonical(paths[j]) ||
           (fs::exists(paths[i]) && fs::exists(paths[j]) && fs::equivalent(paths[i],paths[j])))
            throw std::invalid_argument("output paths must differ from each other and the inputs");
    }
    if(r.mode && !r.surface) throw std::invalid_argument("--bend-mode requires a surface");
    if(!r.mode && (bendSet || r.seed=="bend")) throw std::invalid_argument("missing --bend-mode");
    if(r.mode && !bendSet) o.body.bend=1;
    if(r.interval<0 || r.steps<0) throw std::invalid_argument("invalid step count");
    if(r.problem=="abc" || r.problem=="tgv") {
        if(r.surface) throw std::invalid_argument("surface requires the body case");
        o.immersed=false;
        if(!meshSet && o.wakeTolerance==0) o.adaptEvery=0;
        if(r.problem=="tgv" && !viscositySet) o.viscosity=1/(wave*1600);
    } else if(r.problem!="body") throw std::invalid_argument("unknown case");
    if(r.seed=="nu") o.viscosity.d=1;
    else if(r.seed=="bend") o.body.bend.d=1;
    else if(r.seed=="drive") o.drive.x.d=1;
    else if(r.seed=="wale") o.wale.d=1;
    else if(r.seed=="speed") o.body.speed.d=1;
    else if(r.seed=="radius") o.body.radius.d=1;
    else if(r.seed=="spin") o.body.spin.d=1;
    else if(r.seed=="heave") o.body.heave.d=1;
    else if(r.seed=="stretch") o.body.stretch.d=1;
    else if(r.seed!="none") throw std::invalid_argument("invalid seed");
    if(r.seed=="none") run<double>(r);
    else run<arborflow::Dual>(r);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"ArborFlow LES: "<<e.what()<<'\n';
    return 1;
}
