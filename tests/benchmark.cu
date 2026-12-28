#include <arborflow/solver.cuh>
#include <DeviceArray.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace arborflow;
using Clock=std::chrono::steady_clock;

int main(int argc, char** argv) {
    if(argc!=4) throw std::invalid_argument("usage: benchmark N tangent(0/1) steps");
    Config c;
    c.n=std::stoi(argv[1]);
    c.motion.stretch.d=std::stoi(argv[2]);
    const int steps=std::stoi(argv[3]);
    if(steps<=0) throw std::invalid_argument("positive step count required");
    c.dt=0.0002;
    constexpr int warmup=3;
    std::array<double,5> gpuMs{}, wallMs{};
    cudaEvent_t first,last;
    gpu::check(cudaEventCreate(&first),"create event");
    gpu::check(cudaEventCreate(&last),"create event");
    std::cout<<std::unitbuf<<std::setprecision(12);
    for(int rep=0;rep<int(gpuMs.size());rep++) {
        Solver solver(c);
        solver.advance(warmup);
        gpu::check(cudaDeviceSynchronize(),"warmup");
        auto t0=Clock::now();
        gpu::check(cudaEventRecord(first),"start");
        solver.advance(steps);
        gpu::check(cudaEventRecord(last),"end");
        gpu::check(cudaEventSynchronize(last),"batch");
        wallMs[rep]=std::chrono::duration<double,std::milli>(Clock::now()-t0).count()/steps;
        float ms;
        gpu::check(cudaEventElapsedTime(&ms,first,last),"timing");
        gpuMs[rep]=double(ms)/steps;
        auto a=solver.diagnostics();
        if(a.failures || !(a.weakDivergence<1e-7) ||
           !std::isfinite(a.energy.v) || !std::isfinite(a.energy.d))
            throw std::runtime_error("invalid trajectory");
        std::cout<<"n="<<c.n<<" tangent="<<c.motion.stretch.d<<" warmup="<<warmup
                 <<" steps="<<steps<<" rep="<<rep<<" gpu_ms="<<gpuMs[rep]<<" wall_ms="<<wallMs[rep]
                 <<" E="<<a.energy.v<<" dE="<<a.energy.d
                 <<" weak="<<a.weakDivergence<<" pcg_max="<<a.maxIterations<<'\n';
    }
    std::sort(gpuMs.begin(),gpuMs.end());
    std::sort(wallMs.begin(),wallMs.end());
    std::cout<<"median n="<<c.n<<" tangent="<<c.motion.stretch.d<<" gpu_ms="<<gpuMs[2]
             <<" wall_ms="<<wallMs[2]<<" min="<<gpuMs.front()<<" max="<<gpuMs.back()
             <<" Mnodes_per_s="<<9.*c.n*c.n/(1000*gpuMs[2])<<'\n';
    cudaEventDestroy(first);
    cudaEventDestroy(last);
}
