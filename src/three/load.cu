#include "report.cuh"
#include "kinematics.cuh"
#include <cub/block/block_reduce.cuh>
#include <algorithm>

namespace diffibm::three {
namespace {
struct Integral {
    Tangent p;
    Dual solid;
    __device__ Integral operator+(const Integral& b) const { return {p+b.p,solid+b.solid}; }
};
__device__ Integral reduce(Integral a) {
    using Sum=cub::BlockReduce<Integral,threads>;
    __shared__ typename Sum::TempStorage storage;
    return Sum(storage).Sum(a);
}

// Integrate the projected mixture. A user-prescribed extension has no
// analytic mass model, so subtract its masked momentum at the GLL nodes.
template<class T>
__global__ void integrate(Grid g,const Vec<T>* u,const Boundary<T>* custom,Tangent* p,Dual* solid) {
    Integral a{};
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<nodes*g.count;k+=gridDim.x*blockDim.x) {
        double h=g.cells[k/nodes].h,w=mass(k%nodes)*h*h*h;
        auto v=u[k];
        if(custom) {
            auto b=T(1)-custom[k].mu0;
            a.solid=a.solid+b*w;
            v=v-custom[k].wall*b;
        }
        a.p=a.p+Tangent{v.x,v.y,v.z}*w;
    }
    a=reduce(a);
    if(!threadIdx.x) { p[blockIdx.x]=a.p; solid[blockIdx.x]=a.solid; }
}

// For the built-in bodies the affine motion has unit determinant. Its
// volume and first moments suffice even when the pivot is off-centre.
__device__ void subtractBody(Integral& a,const Frame& f,const double* moments) {
    Tangent first{};
    if(moments) {
        a.solid=moments[0];
        auto scale=f.axes.x/f.axes.z;
        first=rotate({moments[1]*scale,moments[2]/scale,moments[3]},f.cosine,f.sine);
    } else {
        auto r=f.axes.z;
        a.solid=(4*pi/3)*r*r*r;
    }
    a.p=a.p-(f.velocity*a.solid+spin(first,f)+stretch(first,f));
}

template<class T>
__global__ void balance(int n,const Tangent* p,const Dual* solid,const Frame* frame,
                        const double* moments,Tangent drive,const int* step,double dt,
                        const SolveStats* status,Load* last) {
    Integral a{};
    for(int i=threadIdx.x;i<n;i+=threads) a=a+Integral{p[i],solid[i]};
    a=reduce(a);
    if(threadIdx.x || (last->initialized && *step==last->step)) return;
    if(frame) subtractBody(a,*frame,moments);
    Load next{};
    next.step=*step;
    next.initialized=1;
    next.fluidVolume=scalar<T>(1-a.solid);
    for(int j=0;j<3;j++) next.fluidMomentum[j]=scalar<T>(a.p[j]);
    // Periodic outer faces cancel. Fluid-on-solid has the opposite
    // sign to the constraint in the fluid momentum equation.
    if(last->initialized && !status->failures) {
        next.interval=(*step-last->step)*dt;
        auto vf=(last->fluidVolume+next.fluidVolume)*0.5;
        auto force=drive*vf+(last->fluidMomentum-next.fluidMomentum)*(1/next.interval);
        next.valid=vf.v>0 && vf.v<=1+1e-12;
        for(int j=0;j<3;j++) {
            next.force[j]=scalar<T>(force[j]);
            next.valid&=isfinite(next.force[j].v) && isfinite(next.force[j].d);
        }
        if(!next.valid) next.force={};
    }
    *last=next;
}
}
template<class T>
const Load* Monitor<T>::sampleLoad(Grid g,const Vec<T>* projected,const Boundary<T>* custom,
                                   const Frame* frame,const double* moments,const Options& cfg,
                                   const int* step,const SolveStats* status) {
    int n=std::min(blocks(g.count*nodes),4096);
    partialMomentum_.resizeDiscard(n);
    partialVolume_.resizeDiscard(n);
    integrate<<<n,threads>>>(g,projected,custom,partialMomentum_.data(),partialVolume_.data());
    balance<T><<<1,threads>>>(n,partialMomentum_.data(),partialVolume_.data(),
                               cfg.immersed && !custom ? frame : nullptr,moments,cfg.drive,
                               step,cfg.dt,status,load_.data());
    gpu::check(cudaGetLastError(),"periodic momentum balance");
    return load_.data();
}
#define INSTANTIATE(T) \
template const Load* Monitor<T>::sampleLoad(Grid,const Vec<T>*,const Boundary<T>*, \
    const Frame*,const double*,const Options&,const int*,const SolveStats*);
INSTANTIATE(double)
INSTANTIATE(Dual)
#undef INSTANTIATE
} // namespace diffibm::three
