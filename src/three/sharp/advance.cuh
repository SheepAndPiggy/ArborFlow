#pragma once
#include "loads.cuh"
#include "projection.cuh"
#include "remap.cuh"
#include <limits>

namespace arborflow::three::sharp {
namespace weak {
template<class T>
__global__ void remember(int n,const T* impulse,double* next) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<n)next[k]=value(impulse[k]);
}

static __global__ void extrapolate(int n,const double* last,double* older) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<n)older[k]=2.*last[k]-older[k];
}

template<class T>
__global__ void combine(int n,const Vec<T>* old,Vec<T>* stage,const Vec<T>* rhs,double dt,double w) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<n) {
        auto u=w==1. ? old[k]:stage[k];
        stage[k]=old[k]*(1.-w)+(u+rhs[k]*dt)*w;
    }
}

// Only extrapolate impulses of matching SSPRK stages. The pressure
// recovered for physical observations never enters this history.
class StageHistory {
public:
    void enable() {enabled_=true;}
    void reset() {depth_=0;}
    int iterations() const {return iterations_;}
    int accepted() const {return accepted_;}
    void begin(int count,double t,double dt) {
        count_=count;
        if(enabled_ && !depth_) {
            previous_.resizeDiscard(3ull*count);
            older_.resizeDiscard(3ull*count);
        }
        available_=dt==dt_ && std::abs(t-end_)<=8.*std::numeric_limits<double>::epsilon()*
                   (1.+std::abs(t)) ? depth_:0;
        depth_=iterations_=accepted_=0; // a failed stage invalidates the history
        dt_=dt;end_=t+dt;
    }
    const double* guess(int i) {
        if(!available_)return nullptr;
        auto last=previous_.data()+i*count_;
        if(available_==1)return last;
        auto next=older_.data()+i*count_;
        extrapolate<<<blocks(count_),threads>>>(count_,last,next);
        return next;
    }
    template<class T>
    void record(int i,const Projection<T>& pressure) {
        iterations_+=pressure.stats().steps;
        accepted_+=pressure.stats().predicted;
        if(enabled_)remember<<<blocks(count_),threads>>>(count_,pressure.impulse(),older_.data()+i*count_);
    }
    void finish() {
        if(!enabled_)return;
        previous_.swap(older_);
        depth_=available_?2:1;
    }
private:
    int depth_=0,available_=0,count_=0,iterations_=0,accepted_=0;
    bool enabled_=false;
    double dt_=0.,end_=0.;
    gpu::DeviceArray<double> previous_,older_;
};
} // namespace weak

enum class TransferFit { Mass, WallGradient };

// Fixed geometry SSPRK3 for the coupled system. Each substep enforces
// the normal data at its own target time. An unsuccessful projection
// leaves the last accepted state unchanged.
template<class T> class Advance {
public:
    Advance(Coupling<T> op,Transport<T> p,bool cache=true,MatrixWork* scratch=nullptr,
            const AffineStage<T>* map=nullptr)
        :n_(op.space.domain.count*nodes),p_(p),momentum_(op),
         pressure_(op,cache,scratch,map?&map->metric:nullptr),
         state_(n_),stage_(n_),rhs_(n_) {
        if(!(scalar(p.viscosity)>=0. && scalar(p.cw)>=0. &&
             std::isfinite(scalar(p.viscosity)+scalar(p.cw))))
            throw std::invalid_argument("invalid sharp transport parameters");
        if(p.form==Diffusion::Laplace && (scalar(p.cw)!=0. || Dual(p.cw).d!=0.))
            throw std::invalid_argument("the Laplace benchmark uses constant viscosity");
        if(map && (op.space.domain.mesh.open || p.penalty==Penalty::Trace))
            throw std::invalid_argument("affine motion requires a closed domain and area penalty");
    }
    // Called on the inactive frame. Invalidate all state and recompute
    // the operators, retaining only storage capacity.
    void rebind(Coupling<T> op,MatrixWork& scratch) {
        ready_=false;
        history_.reset();
        n_=op.space.domain.count*nodes;
        momentum_.bind(op);
        pressure_.rebuild(op,&scratch);
        state_.resizeDiscard(n_);stage_.resizeDiscard(n_);rhs_.resizeDiscard(n_);
    }
    template<class Data>
    void initialize(Data data,double t,TransferFit fit=TransferFit::Mass) {
        if(!std::isfinite(t))throw std::invalid_argument("invalid initial time");
        selectFrame(data,t);
        history_.reset();
        momentum_.initialize(stage_.data(),data,t);
        if(fit==TransferFit::WallGradient)fitTrace();
        project(stage_.data());
        stage_.swap(state_);
        ready_=true;
    }
    // Called with the source at the desired physical time. Boundary
    // velocity and the input field refer to the same moving frame.
    template<class Data>
    void transfer(const Advance& source,Overlay<T> map,Remap<T>& transfer,Data data,double t,
                  TransferFit fit=TransferFit::Mass) {
        if(!source.ready_ || !std::isfinite(t))throw std::invalid_argument("invalid transfer state");
        if(bool(source.pressure_.metric_)!=bool(pressure_.metric_))
            throw std::invalid_argument("transfer between incompatible velocity frames");
        auto frame=selectFrame(data,t);
        history_.reset();
        auto to=momentum_.coupling().space;
        transfer.apply(map,source.momentum_.coupling().space,source.velocity(),to,stage_.data(),frame);
        momentum_.boundary(data,t);
        if(fit==TransferFit::WallGradient)fitTrace();
        transfer.constrain(map,to,stage_.data(),momentum_.prescribed(),frame,
                           [this](Vec<T>* v,const T* bc){pressure_.project(v,bc,1.e-11,1.e-12,4096);});
        stage_.swap(state_);
        ready_=true;
    }
    // Hold impulses from matching SSPRK stages only. An instantaneous
    // pressure sample has different units and never enters this history.
    void enablePressurePrediction() {history_.enable();}
    // A small warm-start residual can hit the absolute floor before
    // the relative tolerance matters. Keep the instantaneous solve
    // for acceleration and the initial velocity projection separate.
    void setStageAbsoluteTolerance(double atol) {
        if(!(atol>=0. && std::isfinite(atol)))throw std::invalid_argument("invalid stage tolerance");
        stageAtol_=atol;
    }
    int stageIterations() const {return history_.iterations();}
    int predictedStages() const {return history_.accepted();}
    template<class Data>
    void step(Data data,double t,double dt) {
        if(!ready_)throw std::logic_error("initialize before stepping");
        if(!(dt>0. && std::isfinite(t+dt)))throw std::invalid_argument("invalid sharp time step");
        history_.begin(n_/nodes*np,t,dt);
        for(int i=0;i<3;i++) {
            double w=i==0 ? 1.:i==1 ? .25:2./3.;
            double at=i==0 ? t:i==1 ? t+dt:t+.5*dt;
            double target=i==1 ? t+.5*dt:t+dt;
            selectFrame(data,at);
            momentum_.residual(i ? stage_.data():state_.data(),rhs_.data(),data,at,target,p_);
            weak::combine<<<blocks(n_),threads>>>(n_,state_.data(),stage_.data(),rhs_.data(),dt,w);
            pressure_.project(stage_.data(),momentum_.prescribed(),1.e-11,stageAtol_,4096,history_.guess(i));
            history_.record(i,pressure_);
        }
        history_.finish();
        stage_.swap(state_);
    }
    // Instantaneous pressure is the multiplier for the acceleration,
    // K^T du/dt = db/dt. Data::rate supplies the outer velocity derivative.
    // Both returned pressure and acceleration are valid until the next call.
    template<class Data>
    const T* pressure(Data data,double t,Loads<T>* loads=nullptr,T meanPressure=0.) {
        if(!ready_)throw std::logic_error("initialize before sampling pressure");
        if(!std::isfinite(t))throw std::invalid_argument("invalid sample time");
        auto op=momentum_.coupling();
        auto map=selectFrame(data,t);
        auto force=loads ? loads->prepare(op.space.domain.mesh.faceCount):nullptr;
        momentum_.template residual<true>(state_.data(),rhs_.data(),data,t,t,p_,force);
        project(rhs_.data());
        // A prescribed volume mean fixes only the reported absolute load.
        // The solver's own pressure gauge and state remain unchanged.
        if(loads)loads->assemble(op,pressure_.impulse(),rhs_.data(),momentum_.exchanges(),meanPressure,map);
        return pressure_.impulse();
    }
    const Vec<T>* velocity() const {return state_.data();}
    const Vec<T>* acceleration() const {return rhs_.data();}
    const Exchange<T>* exchanges() const {return momentum_.exchanges();}
    Iteration stats(bool derivative=false) const {return pressure_.stats(derivative);}
private:
    // The Piola velocity satisfies the same divergence constraint at
    // every stage. Its pressure correction uses the metric at the RHS
    // evaluation time, including for the non-autonomous third stage.
    template<class Data>
    const AffineStage<T>* selectFrame(const Data& data,double t) {
        if(affine::active<Data>!=bool(pressure_.metric_))
            throw std::invalid_argument("pressure and momentum frames differ");
        if constexpr(affine::active<Data>) {
            auto map=data.affineMap(t);
            pressure_.metric_=&map->metric;
            return map;
        }
        return nullptr;
    }
    void fitTrace() {
        auto space=momentum_.coupling().space;
        if(!space.rotating || space.domain.mesh.open)
            throw std::invalid_argument("wall-gradient transfer requires a closed rotating basis");
        gpu::check(cudaMemcpyAsync(rhs_.data(),stage_.data(),n_*sizeof(Vec<T>),cudaMemcpyDeviceToDevice),
                   "retain unprojected velocity");
        // Two alternating corrections. The caller always projects once
        // more, including any necessary periodic momentum compensation.
        for(int pass=0;pass<2;pass++) {
            project(stage_.data());
            momentum_.fitTrace(rhs_.data(),stage_.data());
        }
    }
    static double scalar(double x){return x;}
    static double scalar(Dual x){return x.v;}
    void project(Vec<T>* u) {
        pressure_.project(u,momentum_.prescribed(),1.e-11,1.e-12,4096);
    }
    int n_;
    bool ready_=false;
    weak::StageHistory history_;
    double stageAtol_=1.e-12;
    Transport<T> p_;
    Momentum<T> momentum_;
    Projection<T> pressure_;
    gpu::DeviceArray<Vec<T>> state_,stage_,rhs_;
};

} // namespace arborflow::three::sharp
