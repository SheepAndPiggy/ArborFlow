#include "mortar.cuh"
#include <type_traits>

namespace arborflow::three {
namespace {
// Apply the 3 x 6 mass-adjoint matrix to one concatenated line of
// lower/upper child values. The middle two traces remain independent.
template<int step,int gap,class V>
__device__ inline V back(const V* line,int k) {
    if(k==0) return line[0]*.5+line[step]*.75-line[gap+step]*.25;
    if(k==2) return line[gap+2*step]*.5+line[gap+step]*.75-line[step]*.25;
    return (line[step]+line[gap+step])*.375+(line[2*step]+line[gap])*.125;
}
template<class V>
__device__ inline V reduceX(const V* fine,int k) {
    int y=k/3;
    return back<1,9>(fine+(y/3)*18+3*(y%3),k%3);
}
template<class V>
__device__ inline V reduceY(const V* partial,int k) {
    return back<3,9>(partial+k%3,k/3);
}

template<class T>
__device__ inline T shuffle(T x,int i) {
    if constexpr(std::is_same_v<T,double>) return __shfl_down_sync(0xffffffff,x,i);
    else return {__shfl_down_sync(0xffffffff,x.v,i),__shfl_down_sync(0xffffffff,x.d,i)};
}
template<class T>
__device__ Vec<T> sumWarp(Vec<T> x) {
    for(int i=16;i;i/=2)
        for(int a=0;a<3;a++) x[a]=x[a]+shuffle(x[a],i);
    return x;
}

template<class T>
__global__ void jumps(Grid grid,const Vec<T>* velocity,Vec<T>* lifts) {
    extern __shared__ double storage[];
    auto jump=reinterpret_cast<Vec<T>*>(storage);
    int id=blockIdx.x, k=threadIdx.x;
    int key=grid.mortars[id], c=key/6, f=key%6;
    auto face=grid.faces[key];
    auto out=lifts+mortarSize*id;
    auto tmp=jump+36;
    if(k<9) tmp[k]=velocity[faceNode(c,f,k)];
    __syncthreads();
    if(k<36) {
        int q=k/9,t=k%9;
        Vec<T> coarse{};
        for(int i=0;i<9;i++) coarse=coarse+tmp[i]*fromLarge(q,t,i);
        int fine=faceNode(face.neighbor[q],f^1,t);
        jump[k]=coarse-velocity[fine];
        out[9+k]=jump[k];
    }
    __syncthreads();
    if(k<18) tmp[k]=reduceX(jump,k);
    __syncthreads();
    if(k<9) out[k]=-reduceY(tmp,k);
}

template<class T> struct Interface {
    Vec<T> u[9], stress[9];
    T viscosity[9];
    Vec<T> fine[36], exchange[36], defect[9];
    T normal[36],partial[18];
    Vec<T> partialFlux[18];
    Vec<T> mean, moment;
    T delta[9];
};

template<class T>
__global__ void rates(Grid grid,const Vec<T>* velocity,const Vec<T>* flow,
                      const Stress<T>* stress,T viscosity,Vec<T>* lifts,bool smooth,double penaltyScale) {
    extern __shared__ double storage[];
    auto& s=*reinterpret_cast<Interface<T>*>(storage);
    int id=blockIdx.x,k=threadIdx.x;
    int key=grid.mortars[id], c=key/6, f=key%6, axis=f/2;
    double sign=2*(f%2)-1;
    auto face=grid.faces[key];
    auto out=lifts+mortarSize*id;
    if(k<9) {
        int j=faceNode(c,f,k);
        s.u[k]=velocity[j];
        s.stress[k]=stress[j].tau.column(axis);
        s.viscosity[k]=stress[j].eddy;
    }
    int q=k/9,t=k%9;
    int fine=k<36 ? faceNode(face.neighbor[q],f^1,t) : 0;
    if(k<36) {
        s.fine[k]=velocity[fine];
        s.normal[k]=flow[fine][axis];
    }
    __syncthreads();
    // The fine normal polynomial generally has more moments than the one
    // coarse RT1 trace. The rank-one term below gives the coupling matrix
    // precisely the required row and column sums on both quadratures.
    if(k<18) s.partial[k]=reduceX(s.normal,k);
    if(k<32) {
        Vec<T> mean{};
        if(k<9) {
            auto u=s.fine[k]+s.fine[9+k]+s.fine[18+k]+s.fine[27+k];
            mean=u*(.25*weight(k%3)*weight(k/3));
        }
        mean=sumWarp(mean);
        if(!k) s.mean=mean;
    }
    __syncthreads();
    if(k<9) {
        T delta=flow[faceNode(c,f,k)][axis]-reduceY(s.partial,k);
        s.delta[k]=delta;
        s.defect[k]=s.u[k]*(delta*(weight(k%3)*weight(k/3)));
    }
    __syncthreads();
    if(k<32) {
        auto moment=sumWarp(k<9 ? s.defect[k] : Vec<T>{});
        if(!k) s.moment=moment;
    }
    if(k<36) {
        Vec<T> traction{};
        T coarseNu=0;
        for(int i=0;i<9;i++) {
            traction=traction+s.stress[i]*fromLarge(q,t,i);
            coarseNu=coarseNu+s.viscosity[i]*(weight(i%3)*weight(i/3));
        }
        T penalty=(viscosity+0.5*(coarseNu+stress[fine].eddy))*
                  (penaltyScale>0. ? penaltyScale : 12/grid.cells[c].h);
        T m=s.normal[k];
        auto jump=out[9+k];
        T normal=normalPenalty(s.fine[k]+jump,s.fine[k]);
        T damping=0.5*upwindSpeed(m,normal,smooth)+penalty;
        auto common=(traction+stress[fine].tau.column(axis))*(0.5*sign)-jump*damping;
        common[axis]=common[axis]-jump[axis]*normal;
        s.exchange[k]=common-s.fine[k]*(0.5*sign*m);
    }
    __syncthreads();
    if(k<18) s.partialFlux[k]=reduceX(s.exchange,k);
    __syncthreads();
    if(k<36) {
        auto sat=stress[fine].tau.column(axis)+(out[9+k]-s.fine[k])*(0.5*s.normal[k])+s.moment*0.5;
        out[9+k]=sat*sign-s.exchange[k];
    }
    if(k<9) {
        Vec<T> back=reduceY(s.partialFlux,k);
        T m=flow[faceNode(c,f,k)][axis];
        out[k]=back+((s.u[k]*m-s.mean*s.delta[k])*0.5-s.stress[k])*sign;
    }
}
}
template<class T>
void mortarJumps(Grid g,const Vec<T>* u,Vec<T>* lifts) {
    if(!g.mortarCount) return;
    jumps<<<g.mortarCount,64,54*sizeof(Vec<T>)>>>(g,u,lifts);
    gpu::check(cudaGetLastError(),"mortar gradient lift");
}
template<class T>
void mortarRates(Grid g,const Vec<T>* u,const Vec<T>* flow,const Stress<T>* stress,
                 T viscosity,Vec<T>* lifts,bool smooth,double penaltyScale) {
    if(!g.mortarCount) return;
    rates<<<g.mortarCount,64,sizeof(Interface<T>)>>>(g,u,flow,stress,viscosity,lifts,smooth,penaltyScale);
    gpu::check(cudaGetLastError(),"mortar common flux");
}
template void mortarJumps(Grid,const Point*,Point*);
template void mortarJumps(Grid,const Tangent*,Tangent*);
template void mortarRates(Grid,const Point*,const Point*,const Stress<double>*,double,Point*,bool,double);
template void mortarRates(Grid,const Tangent*,const Tangent*,const Stress<Dual>*,Dual,Tangent*,bool,double);
} // namespace arborflow::three
