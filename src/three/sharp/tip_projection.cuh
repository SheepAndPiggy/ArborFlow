#pragma once
#include "advance.cuh"

namespace arborflow::three::sharp::edge {
constexpr int order=2*tipCount,lanes=128;

template<class T> struct Probe {
    Tip<T> tip;
    int mode;
    TipVector<T>* edgeTests;
    __device__ Vec<T> velocity(Vec<T> p,double) const {
        TipMode<T> m[tipCount];
        if(!tip.sample(p,m))return {};
        return mode<tipCount?m[mode].pressureGradient:m[mode-tipCount].velocity.u;
    }
    __device__ void initial(Vec<T> p,Vec<T> u,T w,TipVector<T>& sum) const {
        TipMode<T> m[tipCount];
        if(tip.sample(p,m))
            for(int i=0;i<tipCount;i++)sum[i]=sum[i]+w*dot(u,m[i].velocity.u);
    }
};

// Project the integrable r^(-3/2) pressure gradients. In each axial
// patch, start the fan at the corner closest to the tip. The radial
// coordinate is rho^2, so the triangle Jacobian 2 rho^3 cancels the
// singular factor when the tip is that corner.
template<class T>
__global__ void pressureMoments(Space<T> s,Probe<T> probe,weak::Moments<T>* out) {
    int id=blockIdx.x,k=threadIdx.x;
    auto& m=s.domain.mesh;
    auto& f=m.faces[id/2];
    bool right=id%2;
    int piece=right?f.right:f.left;
    if(piece<0)return;
    // The span is parallel to the periodic coordinate. Use its
    // positive orientation throughout, also on reverse incidences.
    auto span=s.frame->e[1];
    if(value(span.x+span.y+span.z)<0.)span=-span;
    if((right?-1.:1.)*value(dot(f.normal,span))<.5)return;
    int c=s.domain.group[piece];
    auto& a=s.mass[c];
    T best=-1.;
    int start=0;
    auto& tip=probe.tip;
    int count=f.polygon.count;
    for(int j=0;j<count;j++) {
        auto x=s.frame->project(f.vertex(j,right));
        T r2=(x.x-tip.end)*(x.x-tip.end)+(x.z-tip.height())*(x.z-tip.height());
        if(!j || value(r2)<value(best)){best=r2;start=j;}
    }
    auto o=f.vertex(start,right);
    T height=2.*dot(o-m.cells[piece].centre,span);
    Gauss8 r(k%8),t(k/8);
    weak::Sum<T> sum;
    extern __shared__ double mem[];
    auto tmp=reinterpret_cast<weak::Term<T>*>(mem);
    for(int j=1;j+1<count;j++) {
        auto b=f.vertex((start+j)%count,right)-o,d=f.vertex((start+j+1)%count,right)-o;
        T jac=dot(f.normal,cross(b,d))*height;
        auto p=o+(b*(1.-t.point)+d*t.point)*(r.point*r.point);
        T w=jac*(2.*r.point*r.point*r.point*r.w*t.w);
        for(int iz=-1;iz<=1;iz++) {
            auto x=p-span*(height*(.5+iz*sqrt(.15)));
            weak::Term<T> term{};
            term.x=a.chart.local(x);
            term.source=probe.velocity(s.frame->project(x),0.);
            term.weight(w*(iz?5./18.:4./9.),a.cubic);
            sum.template add<true>(tmp,term);
        }
    }
    sum.template store<false>(out[id],tmp);
}

template<class T>
__device__ T reduce(T a) {
    extern __shared__ double mem[];
    auto v=reinterpret_cast<T*>(mem);
    int i=threadIdx.x;
    v[i]=a;
    for(int j=lanes/2;j;j/=2) {
        __syncthreads();
        if(i<j)v[i]=v[i]+v[i+j];
    }
    __syncthreads();
    return v[0];
}

template<class T>
__global__ void modalMass(int n,const TipVector<T>* integrals,T* column) {
    T v=0.;
    for(int i=threadIdx.x;i<n;i+=lanes)v=v+integrals[i][blockIdx.x];
    v=reduce(v);
    if(!threadIdx.x)column[blockIdx.x]=v;
}

// Kinetic energy of Vv + S alpha. The polynomial coefficients alone
// omit both the cross term and the singular velocity mass.
template<class T>
__global__ void kinetic(int n,const Vec<T>* u,const TipVector<T>* alpha,
                        const Vec<T>* B,const T* D,T* output) {
    T e=0.;
    for(int i=threadIdx.x;i<n;i+=lanes) {
        auto v=u[i];
        e=e+.5*dot(v,v);
        for(int j=0;j<tipCount;j++)e=e+dot(v,B[j*n+i])*(*alpha)[j];
    }
    if(!threadIdx.x)for(int i=0;i<tipCount;i++)for(int j=0;j<tipCount;j++)
        e=e+.5*(*alpha)[i]*D[i*tipCount+j]*(*alpha)[j];
    e=reduce(e);
    if(!threadIdx.x)*output=e;
}

// L = [G, B], where G=<V,grad Pi>, B=<V,S>. Each additional velocity
// test S has zero divergence, no jump and no normal boundary flux.
template<class T>
__global__ void gram(int n,const Vec<T>* QL,T* M) {
    int i=blockIdx.x,j=blockIdx.y;
    if(j>i)return;
    T v=0.;
    for(int k=threadIdx.x;k<n;k+=lanes)v=v+dot(QL[i*n+k],QL[j*n+k]);
    v=reduce(v);
    if(!threadIdx.x)M[i*order+j]=-v;
}

// In this order the pivots in the pressure block must be negative,
// those in the complementary mass block positive. Refuse loss of rank.
template<class T>
__global__ void factor(T* a,const T* D,int* error) {
    for(int i=0;i<order;i++) {
        T scale=i<tipCount?-a[i*order+i]:D[(i-tipCount)*(tipCount+1)];
        for(int j=0;j<=i;j++) {
            T v=a[i*order+j];
            if(j>=tipCount)v=v+D[(i-tipCount)*tipCount+j-tipCount];
            for(int k=0;k<j;k++)v=v-a[i*order+k]*a[j*order+k]*a[k*order+k];
            if(i==j) {
                double pivot=i<tipCount?-value(v):value(v);
                if(!(value(scale)>0. && pivot>1.e-12*value(scale)) ||
                   !isfinite(pivot) || !isfinite(tangent(v))){*error=i+1;return;}
                a[i*order+i]=v;
            } else a[i*order+j]=v/a[j*order+j];
        }
    }
}

template<class T>
__global__ void moments(int n,const Vec<T>* L,const Vec<T>* projected,
                        const TipVector<T>* integrals,int count,T* out,
                        const Vec<T>* old,const Vec<T>* stage,double w,double scale) {
    int j=blockIdx.x;
    T a=0.;
    if(j>=tipCount) {
        for(int i=threadIdx.x;i<count;i+=lanes)a=a+integrals[i][j-tipCount];
        a=a*scale;
    }
    for(int i=threadIdx.x;i<n;i+=lanes) {
        auto delta=-projected[i];
        if(j>=tipCount && old)delta=delta+old[i]*(1.-w)+stage[i]*w;
        a=a+dot(L[j*n+i],delta);
    }
    a=reduce(a);
    if(!threadIdx.x)out[j]=a;
}

template<class T> struct Coefficients {
    TipVector<T> pressure,speed;
};

template<int size=order,class T>
__global__ void solve(const T* a,T* y,Coefficients<T>* x) {
    for(int i=0;i<size;i++)for(int j=0;j<i;j++)y[i]=y[i]-a[i*order+j]*y[j];
    for(int i=size-1;i>=0;i--) {
        y[i]=y[i]/a[i*order+i];
        for(int j=i+1;j<size;j++)y[i]=y[i]-a[j*order+i]*y[j];
        if constexpr(size==order) {
            if(i<tipCount)x->pressure[i]=y[i];
            else x->speed[i-tipCount]=y[i];
        }
    }
}

template<int size=order,class T>
__global__ void subtract(int n,int np,const Vec<T>* QL,const T* impulses,const T* y,
                         Vec<T>* u,const T* base,T* pressure) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        auto v=u[i];
        for(int j=0;j<size;j++)v=v-QL[n*j+i]*y[j];
        u[i]=v;
    }
    if(pressure && i<np) {
        T q=base[i];
        for(int j=0;j<size;j++)q=q-impulses[np*j+i]*y[j];
        pressure[i]=q;
    }
}

// Condense the additional equations after one standard pressure solve.
// Only homogeneous responses use the precomputed impulse columns.
template<class T> class Correction {
public:
    Correction(Coupling<T> op,Tip<T> tip,Momentum<T>& momentum,Projection<T>& pressure)
        :n_(op.space.domain.count*nodes),np_(op.space.domain.count*np),faces_(op.space.domain.mesh.faceCount),
         raw_(std::size_t(order)*n_),projected_(std::size_t(order)*n_),
         impulses_(std::size_t(order)*np_),loads_(3ull*faces_) {
        gpu::DeviceArray<T> b(np_);
        gpu::DeviceArray<weak::Moments<T>> tmp(2ull*faces_);
        gpu::DeviceArray<int> error(1);error.fillBytes(0);
        tmp.fillBytes(0);
        for(int j=0;j<order;j++) {
            Probe<T> data{tip,j,loads_.data()};
            auto u=projected_.data()+n_*j;
            if(j>=tipCount) {
                momentum.initialize(u,data,0.);
                modalMass<<<tipCount,lanes,lanes*sizeof(T)>>>(2*faces_,loads_.data(),mass_.data()+(j-tipCount)*tipCount);
            } else {
                pressureMoments<<<2*faces_,weak::nq,weak::nq*sizeof(weak::Term<T>)>>>(op.space,data,tmp.data());
                weak::collect<<<op.space.domain.count,32,32*sizeof(Vec<T>)>>>(op.space,tmp.data(),u,b.data(),np);
            }
            gpu::check(cudaMemcpyAsync(raw_.data()+n_*j,u,n_*sizeof(Vec<T>),cudaMemcpyDeviceToDevice),
                       "store tip columns");
            pressure.project(u,nullptr,1.e-12,1.e-13,4096);
            gpu::check(cudaMemcpyAsync(impulses_.data()+np_*j,pressure.impulse(),np_*sizeof(T),
                                       cudaMemcpyDeviceToDevice),"store tip pressures");
        }
        gram<<<dim3(order,order),lanes,lanes*sizeof(T)>>>(n_,projected_.data(),factors_.data());
        factor<<<1,1>>>(factors_.data(),mass_.data(),error.data());
        gpu::check(cudaGetLastError(),"tip Schur factors");
        if(error.download()[0])throw std::runtime_error("rank deficient tip enrichment");
    }
    // At a time stage the velocity unknowns are increments from the
    // SSPRK convex combination. For the initial field and acceleration
    // they are absolute coefficients.
    void apply(Projection<T>& solver,Vec<T>* u,const T* bc,T* pressure=nullptr,
               const Vec<T>* old=nullptr,const Vec<T>* stage=nullptr,double w=0.,double scale=1.,
               const double* guess=nullptr) {
        solver.project(u,bc,1.e-12,1.e-13,4096,guess);
        moments<<<order,lanes,lanes*sizeof(T)>>>(n_,raw_.data(),u,loads_.data(),3*faces_,y_.data(),
                                                old,stage,w,scale);
        solve<<<1,1>>>(factors_.data(),y_.data(),coeff_.data());
        subtract<<<blocks(n_),threads>>>(n_,np_,projected_.data(),impulses_.data(),y_.data(),
                                        u,solver.impulse(),pressure);
        gpu::check(cudaGetLastError(),"tip correction");
    }
    TipVector<T>* integrals(){return loads_.data();}
    const Coefficients<T>* coefficients() const {return coeff_.data();}
    // During a rigid rezone S alpha is already in the new space. The
    // leading LDL block is exactly -G^T Q G. Project only the regular
    // field and the periodic momentum representatives with this block.
    void projectRegular(Projection<T>& solver,Vec<T>* u,const T* bc) {
        solver.project(u,bc,1.e-12,1.e-13,4096);
        moments<T><<<tipCount,lanes,lanes*sizeof(T)>>>(n_,raw_.data(),u,nullptr,0,y_.data(),
                                                        nullptr,nullptr,0.,0.);
        solve<tipCount,T><<<1,1>>>(factors_.data(),y_.data(),nullptr);
        subtract<tipCount,T><<<blocks(n_),threads>>>(n_,0,projected_.data(),nullptr,y_.data(),
                                                    u,nullptr,nullptr);
        gpu::check(cudaGetLastError(),"transfer with slit pressure tests");
    }
    void energy(const Vec<T>* u,const TipVector<T>* a,T* out) const {
        kinetic<<<1,lanes,lanes*sizeof(T)>>>(n_,u,a,raw_.data()+tipCount*n_,mass_.data(),out);
        gpu::check(cudaGetLastError(),"enriched kinetic energy");
    }
private:
    int n_,np_,faces_;
    gpu::DeviceArray<Vec<T>> raw_,projected_;
    gpu::DeviceArray<T> impulses_;
    gpu::DeviceArray<TipVector<T>> loads_;
    gpu::DeviceArray<T> factors_{order*order},y_{order},mass_{tipCount*tipCount};
    gpu::DeviceArray<Coefficients<T>> coeff_{1};
};
} // namespace arborflow::three::sharp::edge
