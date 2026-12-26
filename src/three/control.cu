#include <diffibm/three/control.h>
#include <diffibm/three/solver.cuh>
#include <StlReader.hpp>
#include <VtuReader.hpp>
#include <DeviceArray.hpp>
#include <filesystem>
#include <string>

namespace {
using namespace diffibm::three;
static_assert(sizeof(Point)==3*sizeof(double) && sizeof(Probe<double>)==5*sizeof(double));
static_assert(sizeof(diffibm::Dual)==2*sizeof(double) && sizeof(Probe<diffibm::Dual>)==10*sizeof(double));
thread_local std::string lastError;
struct Event {
    cudaEvent_t event{};
    Event() { gpu::check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming),"create stream event"); }
    ~Event() { cudaEventDestroy(event); }
    void join(cudaStream_t producer,cudaStream_t consumer) {
        if(producer==consumer) return;
        gpu::check(cudaEventRecord(event,producer),"record stream dependency");
        gpu::check(cudaStreamWaitEvent(consumer,event),"wait for stream dependency");
    }
};
struct Env {
    int device;
    Event ready,done;
    std::unique_ptr<Flow> flow;
    std::unique_ptr<DifferentiableFlow> dual;
    explicit Env(const DiffibmConfig& cfg) {
        gpu::check(cudaGetDevice(&device),"get CUDA device");
        if(cfg.layers<0) throw std::invalid_argument("invalid layers");
        Options o;
        o.grid={cfg.roots,cfg.level,unsigned(cfg.layers)};
        o.adaptEvery=cfg.adapt_every;
        o.dt=cfg.dt;
        o.viscosity=cfg.nu;
        o.wale=cfg.wale;
        o.body.origin={cfg.pivot[0],cfg.pivot[1],cfg.pivot[2]};
        o.body.radius=cfg.radius;
        o.body.speed=cfg.speed;
        o.body.heave=cfg.heave;
        o.body.spin=cfg.spin;
        o.body.stretch=cfg.stretch;
        if(cfg.surface) {
            auto ext=std::filesystem::path(cfg.surface).extension();
            if(ext!=".stl" && ext!=".vtu") throw std::invalid_argument("expected .stl or .vtu");
            auto mesh=ext==".stl" ? mesh::readStl(cfg.surface) : mesh::readVtu(cfg.surface);
            if(cfg.directional) dual=std::make_unique<DifferentiableFlow>(o,mesh.geometry);
            else flow=std::make_unique<Flow>(o,mesh.geometry);
        } else if(cfg.directional) dual=std::make_unique<DifferentiableFlow>(o);
        else flow=std::make_unique<Flow>(o);
    }
    void checkDevice() const {
        int current;
        gpu::check(cudaGetDevice(&current),"get CUDA device");
        if(current!=device) throw std::invalid_argument("wrong current CUDA device");
    }
    void checkPointer(const double* ptr) const {
        if(!ptr) throw std::invalid_argument("missing GPU buffer");
        cudaPointerAttributes a{};
        gpu::check(cudaPointerGetAttributes(&a,ptr),"inspect GPU buffer");
        if(a.type!=cudaMemoryTypeDevice || a.device!=device)
            throw std::invalid_argument("expected device memory on the solver GPU");
    }
};
template<class T>
__global__ void packLoad(const Load* load,T* out) {
    for(int i=0;i<3;i++) out[i]=scalar<T>(load->force[i]);
    out[3]=load->interval;
    out[4]=load->valid;
}
template<class T>
void step(Solver<T>& solver,int reset,int n,const double* action,const double* positions,
          int count,double* output) {
    if(reset) solver.reset();
    if(n) solver.advance(n,reinterpret_cast<const T*>(action));
    solver.sample(reinterpret_cast<const Point*>(positions),count,reinterpret_cast<Probe<T>*>(output));
}
}

extern "C" const char* diffibm_error() { return lastError.c_str(); }
extern "C" void* diffibm_create(const DiffibmConfig* cfg) try {
    if(!cfg) throw std::invalid_argument("missing configuration");
    return new Env(*cfg);
} catch(const std::exception& e) {
    lastError=e.what();
    return nullptr;
}
extern "C" void diffibm_destroy(void* handle) {
    delete static_cast<Env*>(handle);
}
extern "C" int diffibm_step(void* handle,int reset,int steps,const double* omega,
                            const double* xyz,int count,double* obs,void* stream) try {
    if(!handle || steps<0 || count<1 || count>INT_MAX/2)
        throw std::invalid_argument("invalid solver, step or sensor count");
    auto& env=*static_cast<Env*>(handle);
    env.checkDevice();
    env.checkPointer(xyz);
    env.checkPointer(obs);
    if(steps) env.checkPointer(omega);
    auto caller=static_cast<cudaStream_t>(stream);
    env.ready.join(caller,nullptr);
    if(env.dual) step(*env.dual,reset,steps,omega,xyz,count,obs);
    else step(*env.flow,reset,steps,omega,xyz,count,obs);
    env.done.join(nullptr,caller);
    return 0;
} catch(const std::exception& e) {
    cudaStreamSynchronize(nullptr);
    lastError=e.what();
    return 1;
}
extern "C" int diffibm_load(void* handle,double* output,void* stream) try {
    if(!handle) throw std::invalid_argument("invalid solver");
    auto& env=*static_cast<Env*>(handle);
    env.checkDevice();
    env.checkPointer(output);
    auto caller=static_cast<cudaStream_t>(stream);
    env.ready.join(caller,nullptr);
    if(env.dual) packLoad<<<1,1>>>(env.dual->sampleLoad(),reinterpret_cast<diffibm::Dual*>(output));
    else packLoad<<<1,1>>>(env.flow->sampleLoad(),output);
    gpu::check(cudaGetLastError(),"pack force observation");
    env.done.join(nullptr,caller);
    return 0;
} catch(const std::exception& e) {
    cudaStreamSynchronize(nullptr);
    lastError=e.what();
    return 1;
}
extern "C" int diffibm_health(void* handle,DiffibmHealth* report) try {
    if(!handle || !report) throw std::invalid_argument("invalid solver or report");
    auto& env=*static_cast<Env*>(handle);
    env.checkDevice();
    Report r=env.dual ? env.dual->report() : env.flow->report();
    *report={r.step,r.leaves,r.changes,r.pressure.failures,r.energy.v,r.energy.d,
             r.fluxDivergence,r.finite};
    return 0;
} catch(const std::exception& e) {
    lastError=e.what();
    return 1;
}
