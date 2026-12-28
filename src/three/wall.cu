#include "ibm.cuh"
#include "sample.cuh"

namespace arborflow::three {
namespace {
// Require uncontaminated leaf polynomials. Fade their influence continuously
// from zero at the fluid edge of the kernel to one a kernel width farther out.
template<class T>
__global__ void supportWeights(Grid g,double eps,const Boundary<T>* b,T* out) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    T a=1;
    for(int j=0;j<nodes;j++) {
        auto q=b[nodes*c+j].distance/eps-1;
        if(value(q)<=0) { a=0; break; }
        if(value(q)<1) a=a*q*q*(3-2*q);
    }
    out[c]=a;
}

template<class T>
__device__ Vec<T> probe(Grid g,const Boundary<T>* band,const T* support,int k,const Vec<T>* u,Point point,
                        int resolution,double distance,double shift,bool& valid,T* normal=nullptr) {
    const auto& b=band[k];
    auto offset=distance-b.distance;
    Vec<T> x=b.normal*offset;
    for(int a=0;a<3;a++) x[a]=x[a]+point[a];
    auto v=interpolate<T,true>(g,resolution,u,x,support,valid);
    auto relative=v-b.wall-b.gradient*offset;
    if(normal) *normal=dot(relative,b.normal);
    return tangentialPart(relative,b.normal)*(1./(distance+shift));
}
// The eight candidate leaves are evaluated concurrently. Only the
// first lane writes the linked traces of this physical location.
constexpr int groups=threads/8;
template<class T>
__global__ void correction(Grid g,double eps,int resolution,const Boundary<T>* band,
                           const T* support,const Vec<T>* projected,Vec<T>* out,double gap,double shift,
                           const unsigned char* visible) {
    int i=blockIdx.x*groups+threadIdx.x/8;
    if(i>=g.locations) return;
    int k=g.representative(i);
    if(threadIdx.x%8==0) for(int j=k;j>=0;j=g.next(j)) out[j]=projected[j];
    const auto& b=band[k];
    int count=visible ? visible[i] : 3;
    if(!count) return;
    T d=b.distance;
    if(value(d)>=2*eps || (value(d)<0 && value(b.extension)==0)) return;
    auto x=g.cells[k/27].node(k%27);
    double h=1./resolution,r=eps+gap*h;
    bool valid=true;
    T reference=0;
    auto l=probe(g,band,support,k,projected,x,resolution,r,shift,valid,&reference);
    if(!valid) return;
    // Solenoidal fields with equal traces have zero relative normal
    // derivative at a smooth wall. Match the quadratic continuation to
    // the projected normal component over the first two kernel widths.
    T q=d/(2*eps);
    T blend=value(d)<0 ? b.extension : 1-q*q*(3-2*q);
    // d and the blend weights refer to the numerical kernel. Along a
    // membrane normal, s measures distance from the material surface.
    T s=d+shift;
    T vn=reference*(s*s/((r+shift)*(r+shift)));
    if(threadIdx.x%8==0) for(int j=k;j>=0;j=g.next(j)) {
        T current=dot(projected[j]-b.wall,b.normal);
        out[j]=projected[j]+b.normal*((vn-current)*blend);
    }
    if(value(d)>=eps || count<2) return;
    auto m=probe(g,band,support,k,projected,x,resolution,r+h,shift,valid);
    if(!valid) return;
    Vec<T> z{};
    if(count==3) z=probe(g,band,support,k,projected,x,resolution,r+2*h,shift,valid);
    else valid=false;
    if(threadIdx.x%8) return;
    auto second=valid ? (z-m*2.+l)*0.5 : Vec<T>{};
    auto t=(d-r)/h;
    auto ratio=l+(m-l)*t+second*(t*(t-1));
    auto profile=ratio*s;
    auto derivative=ratio+(m-l+second*(2*t-1))*(s/h);
    // Geometry, fluid-only samples and polynomial coefficients are
    // common to a point. The projected velocity is trace-specific.
    for(int j=k;j>=0;j=g.next(j)) {
        auto current=tangentialPart(projected[j]-b.wall,b.normal);
        Vec<T> delta;
        if(value(d)>=0) {
            T q=d/eps;
            auto remainder=current-profile*b.mu0-derivative*b.mu1;
            delta=profile+remainder*(q*q*(3-2*q))-current;
        } else {
            delta=(profile-current)*b.extension;
        }
        out[j]=out[j]+delta;
    }
}

template<class T>
__global__ void traction(Grid g,double eps,int resolution,const Boundary<T>* band,
                         const T* support,const Vec<T>* projected,T nu,WallSample<T>* out,double gap,double shift,
                         const unsigned char* visible) {
    int idx=blockIdx.x*groups+threadIdx.x/8;
    if(idx>=g.locations) return;
    int k=g.representative(idx);
    if(threadIdx.x%8==0) for(int j=k;j>=0;j=g.next(j)) out[j]={};
    const auto& b=band[k];
    if(fabs(value(b.distance))>=eps || (visible && visible[idx]<3)) return;
    double h=1./resolution, r=eps+gap*h;
    auto x=g.cells[k/27].node(k%27);
    bool valid=true;
    auto a=probe(g,band,support,k,projected,x,resolution,r,shift,valid);
    auto m=probe(g,band,support,k,projected,x,resolution,r+h,shift,valid);
    auto z=probe(g,band,support,k,projected,x,resolution,r+2*h,shift,valid);
    if(!valid || threadIdx.x%8) return;
    double t=(r+shift)/h;
    auto tau=(wallSlope(a,m,z,t)+tangentialPart(b.strain,b.normal))*nu;
    Vec<T> point=b.normal*(-b.distance-shift);
    for(int i=0;i<3;i++) point[i]=point[i]+x[i];
    for(int j=k;j>=0;j=g.next(j)) out[j]={point,tau,1.};
}
}
template<class T>
void fluidSupport(Grid g,double epsilon,const Boundary<T>* band,T* support) {
    supportWeights<<<blocks(g.count),threads>>>(g,epsilon,band,support);
    gpu::check(cudaGetLastError(),"fluid-only polynomial support");
}
template<class T>
void recover(Grid g,double epsilon,int resolution,const Boundary<T>* band,
             const T* support,const Vec<T>* projected,Vec<T>* physical,double gap,double shift,
             const unsigned char* visible) {
    correction<<<(g.locations+groups-1)/groups,threads>>>(g,epsilon,resolution,band,support,projected,physical,gap,shift,visible);
    gpu::check(cudaGetLastError(),"3D tangential velocity reconstruction");
}
template<class T>
void shear(Grid g,double epsilon,int resolution,const Boundary<T>* band,
           const T* support,const Vec<T>* projected,T viscosity,WallSample<T>* out,double gap,double shift,
           const unsigned char* visible) {
    traction<<<(g.locations+groups-1)/groups,threads>>>(g,epsilon,resolution,band,support,projected,viscosity,out,gap,shift,visible);
    gpu::check(cudaGetLastError(),"3D fluid-side wall shear");
}
#define INSTANTIATE(T) \
template void fluidSupport(Grid,double,const Boundary<T>*,T*); \
template void recover(Grid,double,int,const Boundary<T>*,const T*,const Vec<T>*,Vec<T>*,double,double,const unsigned char*); \
template void shear(Grid,double,int,const Boundary<T>*,const T*,const Vec<T>*,T,WallSample<T>*,double,double,const unsigned char*);
INSTANTIATE(double)
INSTANTIATE(Dual)
#undef INSTANTIATE
} // namespace arborflow::three
