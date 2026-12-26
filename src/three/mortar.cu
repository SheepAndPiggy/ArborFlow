#include "mortar.cuh"

namespace diffibm::three {
namespace {
template<class T>
__global__ void jumps(Grid grid,const Vec<T>* velocity,Vec<T>* lifts) {
    extern __shared__ double storage[];
    auto jump=reinterpret_cast<Vec<T>*>(storage);
    int id=blockIdx.x, k=threadIdx.x;
    int key=grid.mortars[id], c=key/6, f=key%6;
    auto face=grid.faces[key];
    auto out=lifts+mortarSize*id;
    if(k<36) {
        int q=k/9,t=k%9;
        Vec<T> coarse{};
        for(int i=0;i<9;i++) coarse=coarse+velocity[faceNode(c,f,i)]*fromLarge(q,t,i);
        int fine=faceNode(face.neighbor[q],f^1,t);
        jump[k]=coarse-velocity[fine];
        out[9+k]=jump[k];
    }
    __syncthreads();
    if(k<9) {
        Vec<T> back{};
        for(int i=0;i<36;i++) back=back-jump[i]*toLarge(i/9,k,i%9);
        out[k]=back;
    }
}

template<class T> struct Interface {
    Vec<T> u[9], stress[9];
    T viscosity[9];
    Vec<T> fine[36], exchange[36], defect[9];
    T normal[36];
    Vec<T> mean, moment;
    T delta[9];
};

template<class T>
__global__ void rates(Grid grid,const Vec<T>* velocity,const Vec<T>* flow,
                      const Stress<T>* stress,T viscosity,Vec<T>* lifts) {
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
    if(k<9) {
        T delta=flow[faceNode(c,f,k)][axis];
        for(int i=0;i<36;i++) delta=delta-s.normal[i]*toLarge(i/9,k,i%9);
        s.delta[k]=delta;
        s.defect[k]=s.u[k]*(delta*(weight(k%3)*weight(k/3)));
    }
    if(k==9) {
        Vec<T> mean{};
        for(int i=0;i<36;i++) mean=mean+s.fine[i]*(0.25*weight(i%3)*weight(i/3%3));
        s.mean=mean;
    }
    __syncthreads();
    if(k==0) {
        Vec<T> moment{};
        for(int i=0;i<9;i++) moment=moment+s.defect[i];
        s.moment=moment;
    }
    if(k<36) {
        Vec<T> traction{};
        T coarseNu=0;
        for(int i=0;i<9;i++) {
            traction=traction+s.stress[i]*fromLarge(q,t,i);
            coarseNu=coarseNu+s.viscosity[i]*(weight(i%3)*weight(i/3));
        }
        T penalty=(viscosity+0.5*(coarseNu+stress[fine].eddy))*(12/grid.cells[c].h);
        T m=s.normal[k];
        T damping=0.5*safeSqrt(m*m+1e-28)+penalty;
        auto jump=out[9+k];
        auto common=(traction+stress[fine].tau.column(axis))*(0.5*sign)-jump*damping;
        common[axis]=common[axis]-jump[axis]*normalPenalty(s.fine[k]+jump,s.fine[k]);
        s.exchange[k]=common-s.fine[k]*(0.5*sign*m);
    }
    __syncthreads();
    if(k<36) {
        auto sat=stress[fine].tau.column(axis)+(out[9+k]-s.fine[k])*(0.5*s.normal[k])+s.moment*0.5;
        out[9+k]=sat*sign-s.exchange[k];
    }
    if(k<9) {
        Vec<T> back{};
        for(int i=0;i<36;i++) back=back+s.exchange[i]*toLarge(i/9,k,i%9);
        T m=flow[faceNode(c,f,k)][axis];
        out[k]=back+((s.u[k]*m-s.mean*s.delta[k])*0.5-s.stress[k])*sign;
    }
}
}
template<class T>
void mortarJumps(Grid g,const Vec<T>* u,Vec<T>* lifts) {
    if(!g.mortarCount) return;
    jumps<<<g.mortarCount,64,36*sizeof(Vec<T>)>>>(g,u,lifts);
    gpu::check(cudaGetLastError(),"mortar gradient lift");
}
template<class T>
void mortarRates(Grid g,const Vec<T>* u,const Vec<T>* flow,const Stress<T>* stress,
                 T viscosity,Vec<T>* lifts) {
    if(!g.mortarCount) return;
    rates<<<g.mortarCount,64,sizeof(Interface<T>)>>>(g,u,flow,stress,viscosity,lifts);
    gpu::check(cudaGetLastError(),"mortar common flux");
}
template void mortarJumps(Grid,const Point*,Point*);
template void mortarJumps(Grid,const Tangent*,Tangent*);
template void mortarRates(Grid,const Point*,const Point*,const Stress<double>*,double,Point*);
template void mortarRates(Grid,const Tangent*,const Tangent*,const Stress<Dual>*,Dual,Tangent*);
} // namespace diffibm::three
