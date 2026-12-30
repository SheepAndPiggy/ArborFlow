#pragma once
#include "advance.cuh"
#include <cfloat>

namespace arborflow::three::sharp {
namespace affine {
template<class T>
__device__ bool finiteVector(Vec<T> x) {
    for(int i=0;i<3;i++)if(!isfinite(value(x[i])) || !isfinite(tangent(x[i])))return false;
    return true;
}

template<class T>
__device__ bool vanishes(T x,double scale=1.) {
    return fabs(value(x))<=256.*DBL_EPSILON*scale && fabs(tangent(x))<=256.*DBL_EPSILON*scale;
}

template<class T>
__device__ bool same(Vec<T> a,Vec<T> b) {
    for(int i=0;i<3;i++)if(!vanishes(a[i]-b[i],1.+fabs(value(a[i]))+fabs(tangent(a[i]))))return false;
    return true;
}

template<class T>
__device__ bool valid(const AffinePose<T>& a,int axis) {
    if(!finiteVector(a.shift) || !finiteVector(a.velocity) || !finiteVector(a.acceleration))return false;
    // det F, d(det F)/dt and d^2(det F)/dt^2 by multilinearity.
    T J=0.,rate=0.,acc=0.;
    double scale=1.,scale1=1.,scale2=1.;
    for(int i=0;i<3;i++) {
        auto x=a.F.e[i],v=a.Fdot.e[i],g=a.Fddot.e[i];
        if(!finiteVector(x) || !finiteVector(v) || !finiteVector(g))return false;
        for(int j=0;j<3;j++)if(i==axis || j==axis) {
            if(!vanishes(x[j]-double(i==j)) || !vanishes(v[j]) || !vanishes(g[j]))return false;
        }
        int j=(i+1)%3,k=(i+2)%3;
        auto cof=cross(a.F.e[j],a.F.e[k]);
        if(!i)J=dot(x,cof);
        T d=dot(v,cof),dd=dot(g,cof),pair=2.*dot(x,cross(a.Fdot.e[j],a.Fdot.e[k]));
        rate=rate+d;acc=acc+dd+pair;
        scale+=fabs(value(x.x*cof.x))+fabs(tangent(x.x*cof.x));
        scale1+=fabs(value(d))+fabs(tangent(d));
        scale2+=fabs(value(dd))+fabs(tangent(dd))+fabs(value(pair))+fabs(tangent(pair));
    }
    return vanishes(J-1.,scale) && vanishes(rate,scale1) && vanishes(acc,scale2);
}

template<class T>
__global__ void closed(Mesh<T> m,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.faceCount)return;
    auto b=m.faces[i].boundary;
    if(b==Boundary::Box || b==Boundary::Outflow)atomicOr(error,1);
}

template<class T,class Data>
__global__ void evaluateStages(Mesh<T> m,Data data,double time,double dt,
                               const AffineStage<T>* current,AffineStage<T>* stages,int* error) {
    int i=threadIdx.x;
    if(i>=3)return;
    auto a=data.pose(i==0?time:i==1?time+dt:time+.5*dt);
    if(!valid(a,m.axis)) {atomicOr(error,1);return;}
    if(current && !i) {
        auto& prev=current->pose;
        if(!same(m.centreAtCut(),current->centre) ||
           !same(a.shift,prev.shift) || !same(a.velocity,prev.velocity))atomicOr(error,2);
        for(int d=0;d<3;d++)
            if(!same(a.F.e[d],prev.F.e[d]) || !same(a.Fdot.e[d],prev.Fdot.e[d]))atomicOr(error,2);
    }
    auto& out=stages[i];
    out.pose=a;
    out.centre=m.centreAtCut();
    // det F=1, so the cofactor columns are the rows of F^-1.
    auto u=cross(a.F.e[1],a.F.e[2]),v=cross(a.F.e[2],a.F.e[0]),w=cross(a.F.e[0],a.F.e[1]);
    for(int j=0;j<3;j++)out.inverse.e[j]={u[j],v[j],w[j]};
    out.metric={dot(u,u),dot(v,v),dot(w,w),dot(u,v),dot(u,w),dot(v,w)};
}
} // namespace affine

// Spatially uniform, area-preserving transverse map. Each instance
// owns one material discretization, with no inlet or outlet.
template<class T> class AffineRings {
public:
    explicit AffineRings(Coupling<T> op,Transport<T> p,bool cache=true)
        :op_(op),flow_(op,p,cache,nullptr,stages_.data()) {
        auto& m=op_.space.domain.mesh;
        status_.fillBytes(0);
        affine::closed<<<blocks(m.faceCount),threads>>>(m,status_.data());
        if(status_.download()[0])throw std::invalid_argument("affine ring requires a periodic axis");
    }
    template<class Data>
    void initialize(Data data,double t=0.) {
        auto input=sample(data,t,0.,nullptr);
        flow_.initialize(input,t);
        accept(t);
    }
    // Regrid at the accepted time. Both regions cover the same reference
    // annulus and X denotes the same material point on both trees.
    template<class Data>
    void transfer(const AffineRings& source,Overlay<T> map,Remap<T>& remap,Data data) {
        double t=source.time();
        auto input=sample(data,t,0.,source.frame());
        flow_.transfer(source.flow_,map,remap,input,t);
        accept(t);
    }
    template<class Data>
    void step(Data data,double dt) {
        if(!(dt>0.))throw std::invalid_argument("invalid affine time step");
        auto input=sample(data,time_,dt,frame());
        flow_.step(input,time_,dt);
        accept(time_+dt);
    }
    template<class Data>
    const T* pressure(Data data,Loads<T>& loads,T mean=0.) {
        auto input=sample(data,time_,0.,frame());
        return flow_.pressure(input,time_,&loads,mean);
    }
    const Vec<T>* velocity() const {return flow_.velocity();} // reference Piola coefficients
    const AffineStage<T>* frame() const {
        if(!ready_)throw std::logic_error("initialize affine flow first");
        return current_.data();
    }
    void enablePressurePrediction() {flow_.enablePressurePrediction();}
    int stageIterations() const {return flow_.stageIterations();}
    int predictedStages() const {return flow_.predictedStages();}
    double time() const {return time_;}
private:
    template<class Data>
    affine::Pullback<T,Data> sample(Data data,double t,double dt,const AffineStage<T>* current) {
        if(!std::isfinite(t+dt))throw std::invalid_argument("invalid affine time");
        status_.fillBytes(0);
        affine::evaluateStages<T><<<1,32>>>(op_.space.domain.mesh,data,t,dt,
            current,stages_.data(),status_.data());
        auto error=status_.download()[0];
        if(error&1)throw std::invalid_argument("affine motion must preserve volume and the periodic axis");
        if(error)throw std::invalid_argument("discontinuous affine motion");
        return {data,stages_.data(),t,t+dt};
    }
    void accept(double t) {
        gpu::check(cudaMemcpyAsync(current_.data(),stages_.data()+1,sizeof(AffineStage<T>),
                                   cudaMemcpyDeviceToDevice),"accept affine frame");
        time_=t;ready_=true;
    }
    Coupling<T> op_;
    gpu::DeviceArray<AffineStage<T>> stages_{3},current_{1};
    gpu::DeviceArray<int> status_{1};
    Advance<T> flow_;
    double time_=0.;
    bool ready_=false;
};
} // namespace arborflow::three::sharp
