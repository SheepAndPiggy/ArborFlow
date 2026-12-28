#include "mixed.cuh"
#include <arborflow/three/solver.cuh>
#include <type_traits>

namespace arborflow::three {
namespace {
// Normalized in the 3-point GLL inner product on [0,1]. The
// derivative Gram diagonal is (0,12,24), so the local Neumann
// reconstruction requires no matrix storage or global iteration.
__device__ double polynomial(int i,int j) {
    double x=j-1.;
    if(!i) return 1.;
    return i==1 ? rt3*x : sqrt(2.)*.5*(3*x*x-1);
}
__device__ double local(Grid g,const Pressure* impulse,int c,int k) {
    __shared__ Point gradients[nodes];
    __shared__ double modes[nodes];
    gradients[k]=gradient(g,impulse,c,k);
    __syncthreads();
    double sum=0,denom=0;
    for(int a=0;a<3;a++) {
        int i=coordinate(k,a);
        if(!i) continue;
        denom+=12*i;
        for(int j=0;j<nodes;j++) {
            double d=i==1 ? 2*rt3 : 6*sqrt(2.)*(coordinate(j,a)-1);
            for(int t=0;t<3;t++) if(t!=a)
                d*=polynomial(coordinate(k,t),coordinate(j,t));
            sum+=mass(j)*d*gradients[j][a];
        }
    }
    modes[k]=k ? sum*g.cells[c].h/denom : impulse[c].v[0];
    __syncthreads();
    double p=0;
    for(int m=0;m<nodes;m++) {
        double v=modes[m];
        for(int a=0;a<3;a++) v*=polynomial(coordinate(m,a),coordinate(k,a));
        p+=v;
    }
    __syncthreads();
    return p;
}
template<class T>
__global__ void evaluate(Grid g,const Pressure* p,const Pressure* dp,double dt,T* out) {
    int c=blockIdx.x,k=threadIdx.x;
    double v=local(g,p,c,k)/dt;
    if constexpr(std::is_same_v<T,Dual>) out[c*nodes+k]={v,local(g,dp,c,k)/dt};
    else out[c*nodes+k]=v;
}
}
template<class T>
void pressureField(Grid g,const Pressure* p,const Pressure* dp,double dt,T* out) {
    if(!out) throw std::invalid_argument("null pressure output");
    evaluate<<<g.count,nodes>>>(g,p,dp,dt,out);
    gpu::check(cudaGetLastError(),"local pressure reconstruction");
}
template void pressureField(Grid,const Pressure*,const Pressure*,double,double*);
template void pressureField(Grid,const Pressure*,const Pressure*,double,Dual*);
} // namespace arborflow::three
