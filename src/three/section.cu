#include <arborflow/three/section.cuh>
#include "basis.cuh"

namespace arborflow::three {
namespace {
template<class T> __device__ bool finiteScalar(T a) {
    return isfinite(value(a)) && isfinite(tangent(a));
}

template<class T>
__global__ void coefficients(const SurfaceSample<T>* x,const double* s,int n,
                             const SectionReference<T>* ref,WallCoefficients<T>* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    out[i]={};
    auto q=ref->dynamicPressure;
    // Exclude initialization, where the observed pressure is an impulse/dt.
    if(!(value(q)>0 && finiteScalar(q) && value(x[i].shearValid)==1)) return;
    if(value(ref->valid)==1 && value(x[i].valid)==1) {
        T cp=(x[i].pressure+x[i].pressureMean-ref->pressure)/q;
        if(finiteScalar(cp)) {
            out[i].cp=cp;
            out[i].pressureValid=1;
        }
    }
    int a=max(0,i-1),b=min(n-1,i+1);
    if(value(x[a].shearValid)!=1 || value(x[b].shearValid)!=1 ||
       !(isfinite(s[a]) && isfinite(s[b]) && s[b]>s[a])) return;
    auto v=x[b].point-x[a].point;
    if(a<i && i<b) {
        // Three-point derivative on an uneven grid, times s[b]-s[a].
        double l=s[i]-s[a],r=s[b]-s[i];
        if(!(l>0 && r>0)) return;
        auto left=x[i].point-x[a].point,right=x[b].point-x[i].point;
        if(!(value(dot(left,right))>0)) return;
        v=left*(r/l)+right*(l/r);
    }
    auto t=tangentialPart(v,x[i].normal);
    T sq=dot(t,t);
    if(!(value(sq)>1.e-20*value(dot(v,v)))) return;
    T cf=dot(t,x[i].shear)/(root(sq)*q);
    if(finiteScalar(cf)) {
        out[i].cf=cf;
        out[i].shearValid=1;
    }
}

__device__ bool opposite(double a,double b) {
    return (a<0 && b>0) || (a>0 && b<0);
}

template<class T>
__global__ void crossings(const WallCoefficients<T>* x,const double* s,int n,FrictionZero<T>* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    out[i]={};
    if(i+1>=n || value(x[i].shearValid)!=1 || value(x[i+1].shearValid)!=1) return;
    double d=s[i+1]-s[i];
    auto l=x[i].cf,r=x[i+1].cf;
    if(!(d>0 && isfinite(d) && finiteScalar(l) && finiteScalar(r))) return;
    T kind=value(r)>0 ? 1. : -1.;
    if(opposite(value(l),value(r))) {
        T slope=(r-l)/d;
        T station=s[i]-l/slope;
        if(finiteScalar(station) && finiteScalar(slope))
            out[i]={station,slope,kind,T(1.)};
    } else if(value(l)==0 && i>0 && value(x[i-1].shearValid)==1 &&
              isfinite(s[i-1]) && s[i-1]<s[i] && finiteScalar(x[i-1].cf) &&
              opposite(value(x[i-1].cf),value(r))) {
        out[i]={T(s[i]),T(0.),kind,T(0.)};
    }
}
} // namespace

template<class T>
void sectionCoefficients(const SurfaceSample<T>* samples,const double* stations,int count,
                         const SectionReference<T>* reference,WallCoefficients<T>* out) {
    if(count<2 || !samples || !stations || !reference || !out)
        throw std::invalid_argument("a wall section needs at least two points and a pressure reference");
    coefficients<<<1+(count-1)/threads,threads>>>(samples,stations,count,reference,out);
    gpu::check(cudaGetLastError(),"section pressure and signed skin friction");
}

template<class T>
void frictionZeros(const WallCoefficients<T>* values,const double* stations,int count,FrictionZero<T>* out) {
    if(count<2 || !values || !stations || !out)
        throw std::invalid_argument("a friction line needs at least two points");
    crossings<<<1+(count-1)/threads,threads>>>(values,stations,count,out);
    gpu::check(cudaGetLastError(),"section friction sign changes");
}

#define INSTANTIATE(T) \
template void sectionCoefficients(const SurfaceSample<T>*,const double*,int,const SectionReference<T>*,WallCoefficients<T>*); \
template void frictionZeros(const WallCoefficients<T>*,const double*,int,FrictionZero<T>*);
INSTANTIATE(double)
INSTANTIATE(Dual)
#undef INSTANTIATE
} // namespace arborflow::three
