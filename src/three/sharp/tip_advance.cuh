#pragma once
#include "tip_projection.cuh"

namespace arborflow::three::sharp {
namespace edge {
// The straight generators must be periodic, and the entire support
// cylinder must miss the outer boundary and the other tip.
template<class T>
__global__ void check(Space<T> s,Tip<T> tip,octree::GridGeometry box,int* flags) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto& m=s.domain.mesh;
    auto& frame=*s.frame;
    if(!i) {
        auto x=frame.world({tip.end,0.,tip.height()});
        for(int d=0;d<3;d++) {
            if(box.isPeriodic(d) && value(frame.e[1][d])!=0.) {
                if(value(frame.e[0][d])!=0. || value(frame.e[2][d])!=0. ||
                   tangent(frame.e[0][d])!=0. || tangent(frame.e[2][d])!=0.)atomicOr(flags,1);
                flags[2]=d+1;
            } else if(value(frame.e[1][d])!=0. ||
                      !(value(x[d])>box.origin[d]+value(tip.radius) &&
                        value(x[d])<box.upper[d]-value(tip.radius)))atomicOr(flags,1);
        }
    }
    if(i>=m.faceCount)return;
    auto& f=m.faces[i];
    if(f.boundary!=Boundary::Lower && f.boundary!=Boundary::Upper)return;
    for(int j=0;j<f.polygon.count;j++) {
        auto p=frame.project(f.polygon.point[j]);
        T distance=(tip.end-p.x)*double(tip.direction);
        double eps=1.e-12*(1.+fabs(value(tip.end))+fabs(value(tip.height())));
        if(!(fabs(value(p.z-tip.height()))<eps && fabs(tangent(p.z-tip.height()))<eps &&
             value(distance)>=-eps))atomicOr(flags,2);
        if(fabs(value(distance))<eps && fabs(tangent(distance))<eps)atomicOr(flags+1,1);
        if(value(distance)>value(tip.radius))atomicOr(flags+1,2);
    }
}

template<class T,class Data> struct Lift {
    Data data;
    Tip<T> tip;
    T nu;
    const TipVector<T>* strength;
    TipVector<T>* edgeTests;

    __device__ Vec<T> velocity(Vec<T> x,double time) const {return data.velocity(x,time);}
    __device__ Vec<T> rate(Vec<T> x,double time) const {return data.rate(x,time);}
    __device__ Vec<T> force(Vec<T> x,double time) const {return data.force(x,time);}
    __device__ void initial(Vec<T> p,Vec<T> u,T w,TipVector<T>& sum) const {
        TipMode<T> a[tipCount];
        if(tip.sample(p,a))for(int j=0;j<tipCount;j++)sum[j]=sum[j]+w*dot(a[j].velocity.u,u);
    }
    __device__ Vec<T> surface(Vec<T> p,Vec<T> (&basis)[tipCount]) const {
        TipMode<T> a[tipCount];
        if(!tip.sample(p,a))return {};
        Vec<T> u{};
        for(int j=0;j<tipCount;j++) {
            basis[j]=a[j].velocity.u;
            u=u+basis[j]*(*strength)[j];
        }
        return u;
    }

    // The mean test is the constant part of the polynomial field. Its
    // linear extension to the additional test functions is zero.
    __device__ void volume(Vec<T> p,Sample<T>& v,Vec<T> mean,Vec<T>& body,T weight,TipVector<T>& sum) const {
        TipMode<T> a[tipCount];
        if(!tip.sample(p,a))return;
        auto u=v.u;
        for(int j=0;j<tipCount;j++) {
            T c=(*strength)[j];
            body=body-a[j].regular*(nu*c);
            v.u=v.u+a[j].velocity.u*c;
            for(int k=0;k<3;k++)v.grad.col[k]=v.grad.col[k]+a[j].velocity.grad.col[k]*c;
        }
        for(int j=0;j<tipCount;j++) {
            auto& g=a[j].velocity;
            // -<u,R_j> is the transpose of the regular Stokes lift.
            // G^T u=0 removes the singular pressure gradient in it.
            T rhs=dot(g.u,body)-nu*dot(u,a[j].regular);
            for(int k=0;k<3;k++)
                rhs=rhs+.5*v.u[k]*(dot(v.u-mean,g.grad.col[k])-dot(g.u,v.grad.col[k]));
            sum[j]=sum[j]+weight*rhs;
        }
    }
};

template<class T>
__global__ void combine(int n,const Vec<T>* old,const Vec<T>* current,Vec<T>* load,double w,double dt) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)load[i]=old[i]*(1.-w)+(current[i]+load[i]*dt)*w;
}

template<class T>
__global__ void update(const Coefficients<T>* coeff,TipVector<T>* next,const TipVector<T>* old=nullptr,double w=0.) {
    for(int j=0;j<tipCount;j++)
        (*next)[j]=old?(*old)[j]*(1.-w)+(*next)[j]*w+coeff->speed[j]:coeff->speed[j];
}

template<class T>
__global__ void pressureModes(const TipVector<T>* strength,const Coefficients<T>* coeff,T viscosity,
                              TipVector<T>* p,Tip<T> tip,double section,T* mean) {
    for(int j=0;j<tipCount;j++)(*p)[j]=coeff->pressure[j]+(*strength)[j]*viscosity;
    *mean=tip.meanPressure(*p,section);
}

template<class T>
__global__ void trace(Space<T> s,Tip<T> tip,const TipVector<T>* u,const TipVector<T>* pressure,T viscosity,
                      const FaceLoad<T>* regular,const T* meanPressure,Vec<T>* trace) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto& mesh=s.domain.mesh;
    if(i>=mesh.faceCount)return;
    auto& f=mesh.faces[i];
    trace[i]={};
    if(f.boundary!=Boundary::Lower && f.boundary!=Boundary::Upper)return;
    T a=tip.end,b=-tip.end;
    for(int j=0;j<f.polygon.count;j++) {
        auto x=s.frame->project(f.polygon.point[j]);
        T r=double(tip.direction)*(tip.end-x.x);
        if(!j || value(r)<value(a))a=r;
        if(!j || value(r)>value(b))b=r;
    }
    T p=regular[i].pressure-*meanPressure,shear=regular[i].shear.x;
    double side=f.boundary==Boundary::Lower?1.:-1.;
    // Only the even streamfunction carries a pressure jump. The odd
    // mode gives the same signed chordwise shear on both solid faces.
    for(int j=0;j<tipCount;j+=2) {
        T mean=(tip.primitive(b,j/2)-tip.primitive(a,j/2))/(b-a);
        p=p+6.*side*(*pressure)[j]*mean;
        shear=shear+2.*tip.direction*viscosity*(*u)[j+1]*mean;
    }
    trace[i]={p,shear,regular[i].shear.y};
}
} // namespace edge

// X is a world position inside group c. The result uses the orthonormal
// plate frame for both components and derivatives. Request a wall trace
// only with an incident group. There is no point pressure at the tip.
template<class T> struct TipView {
    Coupling<T> op;
    Tip<T> tip;
    const Field<T>* field;
    const T *pressure,*shift,*mean;
    const TipVector<T> *alpha,*beta;
    const Vec<T>* regular; // polynomial coefficients only, for constraint checks

    __device__ bool sample(int c,Vec<T> X,Sample<T>& u,T& p,Vec<T>& dp,bool wall=false) const {
        auto& s=op.space;
        if(c<0 || c>=s.domain.count)return false;
        auto& group=s.domain.groups[c];
        auto point=s.frame->project(X);
        if(wall && !group.wall)return false;
        if((wall || value(point.z)==value(tip.height())) &&
           fabs(value(point.x-tip.end))<=32.*DBL_EPSILON*(1.+fabs(value(tip.end))))return false;
        auto& a=s.mass[c];
        auto d=directions(a.chart,*s.frame);
        auto x=a.chart.local(X),centre=a.chart.local(group.centre);
        u=evaluate(field[c],x,d,a.cubic);
        auto square=curvature(op,c,pressure);
        p=pressureValue(pressure+c*np,x,square,centre)+*shift-*mean;
        dp=pressureGradient(pressure+c*np,x,d,square,centre);
        TipMode<T> m[tipCount];
        if(tip.sample(point,m,wall?-group.wall:0))for(int j=0;j<tipCount;j++) {
            u.u=u.u+m[j].velocity.u*(*alpha)[j];
            for(int k=0;k<3;k++)u.grad.col[k]=u.grad.col[k]+m[j].velocity.grad.col[k]*(*alpha)[j];
            p=p+m[j].pressure*(*beta)[j];
            dp=dp+m[j].pressureGradient*(*beta)[j];
        }
        return true;
    }
};

// Two radial orders of the spanwise-constant slit modes at one tip.
// Both velocity spaces and both pressure spaces advance together.
// Static geometry and constant viscosity.
template<class T> class TipAdvance {
public:
    TipAdvance(Coupling<T> op,octree::GridGeometry grid,Tip<T> tip,T nu)
        :n_(op.space.domain.count*nodes),op_(op),tip_(validate(op.space,grid,tip,nu,section_)),nu_(nu),
         momentum_(op),projection_(op,true),correction_(op,tip_,momentum_,projection_),
         u_(n_),stage_(n_),rhs_(n_),pressure_(op.space.domain.count*np),wall_(op.space.domain.mesh.faceCount) {}

    template<class Data>
    void initialize(Data data,double time=0.) {
        if(!std::isfinite(time))throw std::invalid_argument("invalid tip time");
        history_.reset();
        momentum_.initialize(rhs_.data(),input(data,speed_.data()),time);
        correction_.apply(projection_,rhs_.data(),momentum_.prescribed());
        edge::update<T><<<1,1>>>(correction_.coefficients(),speed_.data());
        gpu::check(cudaGetLastError(),"initialize tip coefficients");
        u_.swap(rhs_);time_=time;ready_=true;sampled_=false;
    }

    // Overlaps validates the same material plate and common frame.
    // Keeping the analytic lift fixed leaves only the regular field in
    // the mixed mass objective. Its constraints include all tip pressures.
    template<class Data>
    void transfer(const TipAdvance& source,Overlay<T> map,Remap<T>& transfer,Data data) {
        Dual radius=tip_.radius,previous=source.tip_.radius;
        if(!source.ready_ || map.old.fluid.plate<0 || map.current.fluid.plate<0 ||
           tip_.direction!=source.tip_.direction || radius.v!=previous.v || radius.d!=previous.d)
            throw std::invalid_argument("incompatible material tip");
        history_.reset();
        transfer.apply(map,source.op_.space,source.regular(),op_.space,stage_.data());
        momentum_.boundary(data,source.time_);
        transfer.constrain(map,op_.space,stage_.data(),momentum_.prescribed(),nullptr,
            [this](Vec<T>* v,const T* bc){correction_.projectRegular(projection_,v,bc);});
        gpu::check(cudaMemcpyAsync(speed_.data(),source.strength(),sizeof(TipVector<T>),
                                   cudaMemcpyDeviceToDevice),"transfer material tip amplitudes");
        u_.swap(stage_);time_=source.time_;ready_=true;sampled_=false;
    }

    template<class Data>
    void step(Data data,double dt) {
        if(!ready_ || !(dt>0. && std::isfinite(time_+dt)))throw std::invalid_argument("invalid tip step");
        history_.begin(n_/nodes*np,time_,dt);
        gpu::check(cudaMemcpyAsync(trial_.data(),speed_.data(),sizeof(TipVector<T>),cudaMemcpyDeviceToDevice),
                   "start tip step");
        for(int j=0;j<3;j++) {
            double w=!j?1.:j==1?.25:2./3.;
            double from=!j?time_:j==1?time_+dt:time_+.5*dt;
            double to=j==1?time_+.5*dt:time_+dt;
            auto current=j?stage_.data():u_.data();
            momentum_.residual(current,rhs_.data(),input(data,trial_.data()),from,to,{nu_,0.});
            edge::combine<<<blocks(n_),threads>>>(n_,u_.data(),current,rhs_.data(),w,dt);
            correction_.apply(projection_,rhs_.data(),momentum_.prescribed(),nullptr,
                              u_.data(),current,w,dt*w,history_.guess(j));
            history_.record(j,projection_);
            edge::update<<<1,1>>>(correction_.coefficients(),trial_.data(),speed_.data(),w);
            gpu::check(cudaGetLastError(),"tip stage");
            stage_.swap(rhs_);
        }
        history_.finish();
        u_.swap(stage_);speed_.swap(trial_);time_+=dt;sampled_=false;
    }

    // Returns wall averages (pressure, chordwise shear, spanwise shear).
    // The total pressure has zero volume mean. The normal
    // pressure derivative is not integrable at the leading singularity.
    template<class Data>
    const Vec<T>* wall(Data data) {
        if(!ready_)throw std::logic_error("initialize tip flow first");
        auto force=loads_.prepare(op_.space.domain.mesh.faceCount);
        momentum_.template residual<true>(u_.data(),rhs_.data(),input(data,speed_.data()),
                                          time_,time_,{nu_,0.},force);
        correction_.apply(projection_,rhs_.data(),momentum_.prescribed(),pressure_.data());
        edge::pressureModes<<<1,1>>>(speed_.data(),correction_.coefficients(),nu_,p_.data(),
                                      tip_,section_,mean_.data());
        loads_.assemble(op_,pressure_.data(),rhs_.data(),momentum_.exchanges(),0.);
        int faces=op_.space.domain.mesh.faceCount;
        edge::trace<<<blocks(faces),threads>>>(op_.space,tip_,speed_.data(),p_.data(),nu_,
                                              loads_.faces(),mean_.data(),wall_.data());
        gpu::check(cudaGetLastError(),"singular plate tractions");
        sampled_=true;
        return wall_.data();
    }
    const Vec<T>* regular() const {return u_.data();}
    const TipVector<T>* strength() const {return speed_.data();}
    const T* energy() {
        if(!ready_)throw std::logic_error("initialize tip flow first");
        correction_.energy(u_.data(),speed_.data(),energy_.data());
        return energy_.data();
    }
    const TipVector<T>* pressureStrength() const {
        if(!sampled_)throw std::logic_error("sample wall pressure at the current time first");
        return p_.data();
    }
    // Borrowed until the next initialization, step or wall observation.
    TipView<T> view() const {
        auto beta=pressureStrength();
        return {op_,tip_,momentum_.field_.data(),pressure_.data(),loads_.pressureShift(),
                mean_.data(),speed_.data(),beta,u_.data()};
    }
    double time() const {return time_;}
    void enablePressurePrediction() {history_.enable();}
    int stageIterations() const {return history_.iterations();}
    int predictedStages() const {return history_.accepted();}

private:
    static Tip<T> validate(Space<T> s,octree::GridGeometry grid,Tip<T> tip,T nu,double& section) {
        if(s.domain.mesh.plate<0 || (tip.direction!=1 && tip.direction!=-1) || !(Dual(nu).v>0. &&
           std::isfinite(Dual(nu).v+Dual(nu).d) && Dual(tip.radius).v>0. &&
           std::isfinite(Dual(tip.radius).v+Dual(tip.radius).d)))
            throw std::invalid_argument("invalid tip, support or viscosity");
        gpu::DeviceArray<int> flags(3);flags.fillBytes(0);
        edge::check<<<blocks(s.domain.mesh.faceCount),threads>>>(s,tip,grid,flags.data());
        auto v=flags.download();
        if(v[0] || v[1]!=3 || !v[2])throw std::invalid_argument("unsupported tip coverage or span");
        section=1.;
        for(int d=0;d<3;d++)if(d!=v[2]-1)section*=grid.upper[d]-grid.origin[d];
        return tip;
    }
    template<class Data>
    edge::Lift<T,Data> input(Data data,const TipVector<T>* speed) {
        return {data,tip_,nu_,speed,correction_.integrals()};
    }
    int n_;
    Coupling<T> op_;
    double section_;
    Tip<T> tip_;
    T nu_;
    Momentum<T> momentum_;
    Projection<T> projection_;
    edge::Correction<T> correction_;
    gpu::DeviceArray<Vec<T>> u_,stage_,rhs_;
    gpu::DeviceArray<TipVector<T>> speed_{1},trial_{1},p_{1};
    gpu::DeviceArray<T> pressure_,mean_{1},energy_{1};
    gpu::DeviceArray<Vec<T>> wall_;
    Loads<T> loads_;
    weak::StageHistory history_;
    double time_=0.;
    bool ready_=false,sampled_=false;
};
} // namespace arborflow::three::sharp
