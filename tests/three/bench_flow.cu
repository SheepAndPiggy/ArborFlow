#include "periodic.cuh"
#include <DeviceArray.hpp>
#include <VtuReader.hpp>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>

using namespace arborflow::three;
namespace {
using Clock=std::chrono::steady_clock;
struct Event {
    cudaEvent_t value{};
    Event() { gpu::check(cudaEventCreate(&value),"create bench event"); }
    ~Event() { cudaEventDestroy(value); }
    void record() { gpu::check(cudaEventRecord(value),"record bench event"); }
    double finish(const Event& start) {
        gpu::check(cudaEventSynchronize(value),"synchronize batch");
        float ms;
        gpu::check(cudaEventElapsedTime(&ms,start.value,value),"elapsed");
        return ms;
    }
};
template<class T> void bench(Options cfg,std::string scene,int steps,const char* file) {
    std::unique_ptr<Solver<T>> engine;
    bool stationary=scene=="fixed-wing" || scene=="fixed-body";
    if(scene=="tgv") {
        cfg.immersed=false;
        cfg.adaptEvery=0;
        cfg.viscosity=1./(1600*benchmark_case::wave);
        engine=std::make_unique<Solver<T>>(cfg,benchmark_case::periodic<T,true>);
    } else if((scene=="wing" || scene=="fixed-wing") && file) {
        auto wing=mesh::readVtu(file);
        cfg.body.origin={.45,.5,.5};
        cfg.body.speed=0;
        cfg.body.heave=.005;
        cfg.body.spin=.8;
        cfg.body.stretch=.04;
        cfg.viscosity=.0000625;
        cfg.background.x=.25;
        if(stationary) cfg.body.heave=cfg.body.spin=cfg.body.stretch=0;
        engine=std::make_unique<Solver<T>>(cfg,wing.geometry);
    } else if(scene=="body" || scene=="fixed-body") {
        if(stationary) {
            cfg.body.speed=cfg.body.heave=cfg.body.spin=cfg.body.stretch=0;
            cfg.background.x=.25;
        }
        if constexpr(std::is_same_v<T,arborflow::Dual>) {
            if(stationary) cfg.body.radius.d=1.;
            else cfg.body.stretch.d=1.;
        }
        engine=std::make_unique<Solver<T>>(cfg);
    } else throw std::invalid_argument("expected body, fixed-body, tgv, wing or fixed-wing with VTU");
    if constexpr(std::is_same_v<T,arborflow::Dual>)
        if(scene!="body" && scene!="fixed-body")
            throw std::invalid_argument("tangent benchmark uses body geometry");

    constexpr int warmup=3;
    Event start,end;
    std::array<double,5> device{},wall{};
    double baseline=0;
    int cells=0;
    for(int i=0;i<5;i++) {
        if(i) engine->reset();
        engine->advance(warmup);
        auto before=engine->report();
        if(i==0) gpu::check(cudaProfilerStart(),"start profile");
        auto a=Clock::now();
        start.record();
        engine->advance(steps);
        end.record();
        device[i]=end.finish(start)/steps;
        wall[i]=std::chrono::duration<double,std::milli>(Clock::now()-a).count()/steps;
        if(i==0) gpu::check(cudaProfilerStop(),"end profile");
        auto d=engine->report();
        if(!d.finite || d.pressure.failures || d.fluxDivergence>1e-7)
            throw std::runtime_error("invalid benchmark state");
        if(!i) baseline=d.energy.v;
        if(std::abs(d.energy.v-baseline)>1e-11) {
            std::cerr<<std::setprecision(16)<<"reset mismatch at rep "<<i<<" E="<<d.energy.v
                     <<" baseline="<<baseline<<" cells="<<d.leaves<<" initial="<<before.energy.v<<'\n';
            throw std::runtime_error("nonreproducible state");
        }
        cells=d.leaves;
        std::cout<<"rep="<<i<<" leaves="<<before.leaves<<".."<<cells
                 <<" changes="<<d.changes-before.changes<<" pcg="<<d.pressure.iterations-before.pressure.iterations
                 <<" energy="<<d.energy.v<<" dE="<<d.energy.d<<" flux_div="<<d.fluxDivergence
                 <<" device_ms="<<device[i]<<" wall_ms="<<wall[i]<<'\n';
    }
    std::sort(device.begin(),device.end());
    std::sort(wall.begin(),wall.end());
    std::cout<<"median "<<scene<<" roots="<<cfg.grid.roots<<" level="<<cfg.grid.level
             <<" tangent="<<std::is_same_v<T,arborflow::Dual><<" steps="<<steps<<" leaves="<<cells
             <<" dt="<<cfg.dt<<" gpu_ms="<<device[2]<<" wall_ms="<<wall[2]
             <<" min="<<wall[0]<<" max="<<wall[4]<<'\n';
}
}
int main(int argc,char** argv) {
    std::cout<<std::setprecision(10)<<std::unitbuf;
    if(argc<6) throw std::invalid_argument("bench_3d_flow case roots level tangent steps [mesh.vtu] [--commuting-transfer] [--smooth-solid] [--dt=seconds]");
    Options cfg;
    cfg.dt=.0004;
    while(argc>6) {
        std::string flag=argv[argc-1];
        if(flag=="--commuting-transfer") cfg.commutingTransfer=true;
        else if(flag=="--smooth-solid") cfg.smoothSolid=true;
        else if(flag.starts_with("--dt=")) cfg.dt=std::stod(flag.substr(5));
        else break;
        --argc;
    }
    cfg.grid.roots=std::stoi(argv[2]);
    cfg.grid.level=std::stoi(argv[3]);
    if(!(cfg.dt>0 && std::isfinite(cfg.dt))) throw std::invalid_argument("invalid time step");
    int steps=std::stoi(argv[5]);
    if(steps<=0) throw std::invalid_argument("positive step count required");
    const char* file=argc>6 ? argv[6] : nullptr;
    if(std::stoi(argv[4])) bench<arborflow::Dual>(cfg,argv[1],steps,file);
    else bench<double>(cfg,argv[1],steps,file);
}
