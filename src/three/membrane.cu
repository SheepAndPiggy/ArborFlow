#include "membrane.cuh"

namespace arborflow::three::sheet {
namespace {
template<class T>
__global__ void fit(Grid g,const Boundary<T>* band,double eps,bool linear,T* scale,double* w,double* dw) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.locations) return;
    int k=g.representative(i);
    // Geometry can be shared across a coarse/fine junction. The GLL
    // weight belongs to the trace. Periodic seams split the coordinate
    // list, so its membership must not change a fine trace's weight.
    int fine=k;
    while(fine>=0 && g.cells[fine/nodes].h>=3*eps) fine=g.next(fine);
    T s=fine>=0 ? multiplier(band[fine],eps,fine%nodes,linear) : T(1.);
    for(int j=k;j>=0;j=g.next(j)) {
        T t=g.cells[j/nodes].h<3*eps ? s : T(1.);
        scale[j]=t;
        if(dw) dw[j]=w[j]*tangent(t)+dw[j]*value(t);
        w[j]*=value(t);
    }
}

template<class T>
__global__ void unscale(int n,const Boundary<T>* band,const T* scale,const Vec<T>* u,Vec<T>* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    T s=scale[i];
    if(value(s)==1 && tangent(s)==0) out[i]=u[i];
    else {
        auto v=band[i].wall;
        out[i]=v+(u[i]-v)*(1./s);
    }
}
}

template<class T>
void prepare(Grid g,const Boundary<T>* b,double eps,bool linear,T* scale,double* w,double* dw) {
    fit<<<blocks(g.locations),threads>>>(g,b,eps,linear,scale,w,dw);
    gpu::check(cudaGetLastError(),"membrane GLL moment fit");
}
template<class T>
void recoverProjection(int n,const Boundary<T>* b,const T* scale,const Vec<T>* u,Vec<T>* out) {
    unscale<<<blocks(n),threads>>>(n,b,scale,u,out);
    gpu::check(cudaGetLastError(),"membrane physical projection");
}
#define INSTANTIATE(T) \
template void prepare(Grid,const Boundary<T>*,double,bool,T*,double*,double*); \
template void recoverProjection(int,const Boundary<T>*,const T*,const Vec<T>*,Vec<T>*);
INSTANTIATE(double)
INSTANTIATE(Dual)
#undef INSTANTIATE
} // namespace arborflow::three::sheet
