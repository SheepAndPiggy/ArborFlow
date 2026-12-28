#include <arborflow/three/control.h>
#include <arborflow/three/section.cuh>
#include <arborflow/three/surface_input.hpp>
#include <DeviceArray.hpp>
#include <string>

namespace {
using namespace arborflow::three;
static_assert(sizeof(Point)==3*sizeof(double) && sizeof(Probe<double>)==5*sizeof(double));
static_assert(sizeof(arborflow::Dual)==2*sizeof(double) && sizeof(Probe<arborflow::Dual>)==10*sizeof(double));
static_assert(sizeof(SurfaceSite)==4*sizeof(double) && sizeof(SurfaceSample<double>)==13*sizeof(double));
static_assert(sizeof(SurfaceSample<arborflow::Dual>)==26*sizeof(double));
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
    int facets=0;
    bool flexible=false;
    Event ready,done;
    std::unique_ptr<Flow> flow;
    std::unique_ptr<DifferentiableFlow> dual;
    Env(const ArborFlowConfig& cfg,const ArborFlowCase* scenario,double wake,double gap,int wallType,
        bool periodic,SurfaceDesign design={},cudaStream_t caller=nullptr) {
        gpu::check(cudaGetDevice(&device),"get CUDA device");
        if(cfg.layers<0) throw std::invalid_argument("invalid layers");
        Options o;
        o.grid={cfg.roots,cfg.level,unsigned(cfg.layers)};
        o.adaptEvery=cfg.adapt_every;
        o.wakeTolerance=wake;
        o.probeGap=gap;
        o.wallBand=(wallType&ARBORFLOW_WALL_BAND)!=0;
        o.commutingTransfer=(wallType&ARBORFLOW_COMMUTING_TRANSFER)!=0;
        o.smoothUpwind=(wallType&ARBORFLOW_SMOOTH_UPWIND)!=0;
        o.smoothSolid=(wallType&ARBORFLOW_SMOOTH_SOLID)!=0;
        wallType&=~(ARBORFLOW_WALL_BAND|ARBORFLOW_COMMUTING_TRANSFER|ARBORFLOW_SMOOTH_UPWIND|ARBORFLOW_SMOOTH_SOLID);
        if(wallType<ARBORFLOW_SOLID || wallType>ARBORFLOW_MOMENT_SHEET)
            throw std::invalid_argument("unknown immersed boundary type");
        o.membrane=wallType!=ARBORFLOW_SOLID;
        o.membraneMoment=wallType==ARBORFLOW_MOMENT_SHEET;
        o.membraneShift=wallType==ARBORFLOW_MID_SURFACE || o.membraneMoment;
        o.periodicSurface=periodic;
        o.dt=cfg.dt;
        o.viscosity=cfg.nu;
        o.wale=cfg.wale;
        o.body.origin={cfg.pivot[0],cfg.pivot[1],cfg.pivot[2]};
        o.body.radius=cfg.radius;
        o.body.speed=cfg.speed;
        o.body.heave=cfg.heave;
        o.body.spin=cfg.spin;
        o.body.stretch=cfg.stretch;
        if(scenario) {
            o.background.x=scenario->background;
            o.drive.x=scenario->drive;
            o.body.bend=scenario->bend;
            flexible=scenario->mode!=nullptr;
            if(flexible && !cfg.surface) throw std::invalid_argument("bending requires a surface");
        }
        if(cfg.surface) {
            auto input=readSurface(cfg.surface,flexible ? scenario->mode : nullptr);
            ready.join(caller,nullptr);
            if(cfg.directional) dual=std::make_unique<DifferentiableFlow>(o,input.wall,nullptr,input.mode,design);
            else flow=std::make_unique<Flow>(o,input.wall,nullptr,input.mode,design);
            done.join(nullptr,caller);
            facets=int(input.wall.triangles.size());
        } else if(cfg.directional) dual=std::make_unique<DifferentiableFlow>(o);
        else flow=std::make_unique<Flow>(o);
    }
    void checkDevice() const {
        int current;
        gpu::check(cudaGetDevice(&current),"get CUDA device");
        if(current!=device) throw std::invalid_argument("wrong current CUDA device");
    }
    void checkPointer(const void* ptr) const {
        if(!ptr) throw std::invalid_argument("missing GPU buffer");
        cudaPointerAttributes a{};
        gpu::check(cudaPointerGetAttributes(&a,ptr),"inspect GPU buffer");
        if(a.type!=cudaMemoryTypeDevice || a.device!=device)
            throw std::invalid_argument("expected device memory on the solver GPU");
    }
};
__global__ void packLeaves(Grid g,int64_t* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.count)return;
    out[2*i]=static_cast<int64_t>(g.codes[i]);
    out[2*i+1]=g.levels[i];
}
template<class T>
__global__ void packLoad(const Load* load,T* out) {
    for(int i=0;i<3;i++) out[i]=scalar<T>(load->force[i]);
    out[3]=load->interval;
    out[4]=load->valid;
}
template<class T>
__global__ void packSurface(SurfaceView<T> view,T* total,T* faces) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=view.count) return;
    if(i==0) {
        const auto& load=*view.total;
        for(int j=0;j<3;j++) {
            total[j]=load.pressureForce[j];
            total[3+j]=load.viscousForce[j];
            total[6+j]=load.moment[j];
        }
        total[9]=load.area;
        total[10]=load.coverage;
        total[11]=load.valid;
    }
    const auto& f=view.facets[i];
    auto dst=faces+12*size_t(i);
    dst[0]=f.pressure;
    for(int j=0;j<3;j++) {
        dst[1+j]=f.viscous[j];
        dst[4+j]=f.normal[j];
        dst[8+j]=f.moment[j];
    }
    dst[7]=f.area;
    dst[11]=f.coverage;
}
template<class T>
void step(Solver<T>& solver,int reset,int n,const double* action,const double* positions,
          int count,double* output,bool flexible) {
    if(reset) solver.reset();
    if(n) {
        auto data=reinterpret_cast<const T*>(action);
        solver.advance(n,data,flexible ? data+1 : nullptr);
    }
    solver.sample(reinterpret_cast<const Point*>(positions),count,reinterpret_cast<Probe<T>*>(output));
}
}

extern "C" const char* arborflow_error() { return lastError.c_str(); }
extern "C" void* arborflow_create(const ArborFlowConfig* cfg) {
    return arborflow_create_case(cfg,nullptr);
}
extern "C" void* arborflow_create_case(const ArborFlowConfig* cfg,const ArborFlowCase* scenario) {
    return arborflow_create_adaptive(cfg,scenario,0.);
}
extern "C" void* arborflow_create_adaptive(const ArborFlowConfig* cfg,const ArborFlowCase* scenario,
                                          double wake) {
    return arborflow_create_wall(cfg,scenario,wake,1.,0);
}
extern "C" void* arborflow_create_wall(const ArborFlowConfig* cfg,const ArborFlowCase* scenario,
                                      double wake,double gap,int membrane) {
    return arborflow_create_periodic(cfg,scenario,wake,gap,membrane,0);
}
extern "C" void* arborflow_create_periodic(const ArborFlowConfig* cfg,const ArborFlowCase* scenario,
                                          double wake,double gap,int membrane,int periodic) {
    return arborflow_create_interface(cfg,scenario,wake,gap,membrane ? ARBORFLOW_SHEET : ARBORFLOW_SOLID,periodic);
}
extern "C" void* arborflow_create_interface(const ArborFlowConfig* cfg,const ArborFlowCase* scenario,
                                           double wake,double gap,int wallType,int periodic) try {
    if(!cfg) throw std::invalid_argument("missing configuration");
    return new Env(*cfg,scenario,wake,gap,wallType,periodic!=0);
} catch(const std::exception& e) {
    lastError=e.what();
    return nullptr;
}
extern "C" void* arborflow_create_design(const ArborFlowConfig* cfg,const ArborFlowCase* scenario,
                                       double wake,double gap,int wallType,int periodic,
                                       const double* offset,const double* direction,int n,void* stream) try {
    if(!cfg || !cfg->surface || n<1 || (!offset && !direction))
        throw std::invalid_argument("design requires a surface and vertex data");
    SurfaceDesign design;
    if(offset) design.displacement={reinterpret_cast<const Point*>(offset),size_t(n)};
    if(direction) design.direction={reinterpret_cast<const Point*>(direction),size_t(n)};
    return new Env(*cfg,scenario,wake,gap,wallType,periodic!=0,design,static_cast<cudaStream_t>(stream));
} catch(const std::exception& e) {
    cudaStreamSynchronize(nullptr);
    lastError=e.what();
    return nullptr;
}
extern "C" void arborflow_destroy(void* handle) {
    delete static_cast<Env*>(handle);
}
extern "C" int arborflow_step(void* handle,int reset,int steps,const double* omega,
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
    if(env.dual) step(*env.dual,reset,steps,omega,xyz,count,obs,env.flexible);
    else step(*env.flow,reset,steps,omega,xyz,count,obs,env.flexible);
    env.done.join(nullptr,caller);
    return 0;
} catch(const std::exception& e) {
    cudaStreamSynchronize(nullptr);
    lastError=e.what();
    return 1;
}
extern "C" int arborflow_load(void* handle,double* output,void* stream) try {
    if(!handle) throw std::invalid_argument("invalid solver");
    auto& env=*static_cast<Env*>(handle);
    env.checkDevice();
    env.checkPointer(output);
    auto caller=static_cast<cudaStream_t>(stream);
    env.ready.join(caller,nullptr);
    if(env.dual) packLoad<<<1,1>>>(env.dual->sampleLoad(),reinterpret_cast<arborflow::Dual*>(output));
    else packLoad<<<1,1>>>(env.flow->sampleLoad(),output);
    gpu::check(cudaGetLastError(),"pack force observation");
    env.done.join(nullptr,caller);
    return 0;
} catch(const std::exception& e) {
    cudaStreamSynchronize(nullptr);
    lastError=e.what();
    return 1;
}
extern "C" int arborflow_leaf_layout(void* handle,int64_t* output,int count,void* stream) try {
    if(!handle) throw std::invalid_argument("invalid solver");
    auto& env=*static_cast<Env*>(handle);
    env.checkDevice();
    auto g=env.dual ? env.dual->grid() : env.flow->grid();
    if(!output && count==0)return g.count;
    if(count!=g.count) throw std::invalid_argument("unexpected octree leaf count");
    env.checkPointer(output);
    auto caller=static_cast<cudaStream_t>(stream);
    env.ready.join(caller,nullptr);
    packLeaves<<<1+(count-1)/128,128>>>(g,output);
    gpu::check(cudaGetLastError(),"pack octree layout");
    env.done.join(nullptr,caller);
    return g.count;
} catch(const std::exception& e) {
    cudaStreamSynchronize(nullptr);
    lastError=e.what();
    return -1;
}
extern "C" int arborflow_facet_count(void* handle) {
    return handle ? static_cast<Env*>(handle)->facets : 0;
}
extern "C" int arborflow_surface_load(void* handle,double* total,double* faces,int count,void* stream) try {
    if(!handle || count<=0 || count!=arborflow_facet_count(handle) || total==faces)
        throw std::invalid_argument("expected distinct outputs for an imported triangle surface");
    auto& env=*static_cast<Env*>(handle);
    env.checkDevice();
    env.checkPointer(total);
    env.checkPointer(faces);
    auto caller=static_cast<cudaStream_t>(stream);
    env.ready.join(caller,nullptr);
    int blocks=1+(count-1)/128;
    if(env.dual)
        packSurface<<<blocks,128>>>(env.dual->surfaceLoad(),reinterpret_cast<arborflow::Dual*>(total),
                                    reinterpret_cast<arborflow::Dual*>(faces));
    else packSurface<<<blocks,128>>>(env.flow->surfaceLoad(),total,faces);
    gpu::check(cudaGetLastError(),"pack surface observations");
    env.done.join(nullptr,caller);
    return 0;
} catch(const std::exception& e) {
    cudaStreamSynchronize(nullptr);
    lastError=e.what();
    return 1;
}
extern "C" int arborflow_sample_surface(void* handle,const double* sites,int count,
                                      double* output,void* stream) try {
    if(!arborflow_facet_count(handle) || count<=0 || sites==output)
        throw std::invalid_argument("expected imported mesh and distinct surface probe buffers");
    auto& env=*static_cast<Env*>(handle);
    env.checkDevice();
    env.checkPointer(sites);
    env.checkPointer(output);
    auto caller=static_cast<cudaStream_t>(stream);
    auto points=reinterpret_cast<const SurfaceSite*>(sites);
    env.ready.join(caller,nullptr);
    if(env.dual)
        env.dual->sampleSurface(points,count,reinterpret_cast<SurfaceSample<arborflow::Dual>*>(output));
    else env.flow->sampleSurface(points,count,reinterpret_cast<SurfaceSample<double>*>(output));
    env.done.join(nullptr,caller);
    return 0;
} catch(const std::exception& e) {
    cudaStreamSynchronize(nullptr);
    lastError=e.what();
    return 1;
}
namespace {
template<class T>
void section(const double* input,const double* s,int n,const double* reference,double* output) {
    static_assert(sizeof(SectionReference<T>)==3*sizeof(T));
    static_assert(sizeof(WallCoefficients<T>)==4*sizeof(T) && sizeof(FrictionZero<T>)==4*sizeof(T));
    if(reference)
        sectionCoefficients(reinterpret_cast<const SurfaceSample<T>*>(input),s,n,
                            reinterpret_cast<const SectionReference<T>*>(reference),
                            reinterpret_cast<WallCoefficients<T>*>(output));
    else
        frictionZeros(reinterpret_cast<const WallCoefficients<T>*>(input),s,n,
                      reinterpret_cast<FrictionZero<T>*>(output));
}
int line(void* handle,const double* input,const double* stations,int count,const double* reference,
         double* output,void* stream) try {
    if(!handle || count<2 || input==output || stations==output || reference==output)
        throw std::invalid_argument("expected wall section and distinct output buffer");
    auto& env=*static_cast<Env*>(handle);
    env.checkDevice();
    env.checkPointer(input);
    env.checkPointer(stations);
    if(reference) env.checkPointer(reference);
    env.checkPointer(output);
    auto caller=static_cast<cudaStream_t>(stream);
    env.ready.join(caller,nullptr);
    if(env.dual) section<arborflow::Dual>(input,stations,count,reference,output);
    else section<double>(input,stations,count,reference,output);
    env.done.join(nullptr,caller);
    return 0;
} catch(const std::exception& e) {
    cudaStreamSynchronize(nullptr);
    lastError=e.what();
    return 1;
}
}
extern "C" int arborflow_section(void* h,const double* samples,const double* s,int n,
                               const double* reference,double* output,void* stream) {
    if(!reference) {
        lastError="missing section reference";
        return 1;
    }
    return line(h,samples,s,n,reference,output,stream);
}
extern "C" int arborflow_friction_zeros(void* h,const double* values,const double* s,int n,
                                      double* output,void* stream) {
    return line(h,values,s,n,nullptr,output,stream);
}
extern "C" int arborflow_health(void* handle,ArborFlowHealth* report) try {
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
