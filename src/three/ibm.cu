#include "ibm.cuh"
#include "mortar.cuh"

namespace diffibm::three {
namespace {
__device__ Dual wrap(Dual x) { return x-nearbyint(x.v); }

// For an ellipsoid y_i^2 / a_i^2 = 1, its closest point to p is
// y_i=a_i^2 p_i/(a_i^2+lambda). The constraint is monotone in the
// tubular neighborhood. Differentiate its root, not the search branches.
__device__ Tangent foot(Tangent p,Tangent a,double lo,double hi) {
    Point aa=value(a),x=value(p);
    Point sq{aa.x*aa.x,aa.y*aa.y,aa.z*aa.z};
    for(int iter=0;iter<54;iter++) {
        double mid=0.5*(lo+hi);
        double u=x.x/(sq.x+mid),v=x.y/(sq.y+mid),w=x.z/(sq.z+mid);
        if(sq.x*u*u+sq.y*v*v+sq.z*w*w>1) lo=mid;
        else hi=mid;
    }
    Dual lambda=hi,f=-1;
    double slope=0;
    for(int i=0;i<3;i++) {
        Dual u=a[i]*p[i]/(a[i]*a[i]+lambda);
        f=f+u*u;
        slope-=2*u.v*u.v/(sq[i]+hi);
    }
    lambda.d=-f.d/slope;
    Tangent y;
    for(int i=0;i<3;i++) y[i]=a[i]*a[i]*p[i]/(a[i]*a[i]+lambda);
    return y;
}

__device__ Tangent rotate(Tangent u,Dual c,Dual s) {
    return {c*u.x-s*u.y,s*u.x+c*u.y,u.z};
}
__device__ Tangent stretch(Tangent u,const Frame& frame) {
    auto p=rotate(u,frame.cosine,-frame.sine);
    return rotate({p.x,-p.y,0},frame.cosine,frame.sine)*frame.rate;
}
__device__ Tangent spin(Tangent u,const Frame& frame) {
    return {-frame.spin*u.y,frame.spin*u.x,0};
}
template<class T>
__device__ Boundary<T> ellipsoid(Point point,const Frame& frame,double eps) {
    Boundary<T> b{};
    Tangent r{wrap(point.x-frame.center.x),wrap(point.y-frame.center.y),wrap(point.z-frame.center.z)};
    auto axes=frame.axes;
    Dual large=axes.x.v>axes.y.v ? axes.x : axes.y;
    Dual small=axes.x.v<axes.y.v ? axes.x : axes.y;
    if(axes.z.v>large.v) large=axes.z;
    if(axes.z.v<small.v) small=axes.z;
    double radius2=dot(value(r),value(r));
    double outer=large.v+2*eps;
    if(radius2>=outer*outer) { b.distance=2*eps; b.mu0=1; return b; }
    b.wall=convert<T>(frame.velocity+spin(r,frame)+stretch(r,frame));
    Dual reach=small*small/large;
    Dual depth=reach.v>=3*eps ? Dual(2*eps) : (reach+eps)*0.5;
    double inner=small.v-depth.v;
    if(radius2<=inner*inner) { b.distance=scalar<T>(-depth); return b; }
    auto p=rotate(r,frame.cosine,-frame.sine);
    double lo=-depth.v*large.v;
    double f=0;
    for(int i=0;i<3;i++) {
        double a=axes[i].v, y=a*p[i].v/(a*a+lo);
        f+=y*y;
    }
    if(f<=1) { b.distance=scalar<T>(-depth); return b; }
    auto y=foot(p,axes,lo,large.v*sqrt(radius2));
    Tangent normal;
    for(int i=0;i<3;i++) normal[i]=y[i]/(axes[i]*axes[i]);
    normal=normal*(1/root(dot(normal,normal)));
    Dual d=dot(p-y,normal);
    auto n=rotate(normal,frame.cosine,frame.sine);
    b.normal=convert<T>(n);
    auto deformation=stretch(n,frame);
    b.gradient=convert<T>(deformation+spin(n,frame));
    b.strain=convert<T>(deformation*2.);
    return moments(b,scalar<T>(d),eps,scalar<T>(depth));
}

template<class T>
__global__ void geometry(Grid g,const Frame* frame,double eps,Boundary<T>* band) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<g.count*nodes) band[k]=ellipsoid<T>(g.cells[k/27].node(k%27),*frame,eps);
}
template<class T>
__global__ void coefficients(int count,const Boundary<T>* b,T* fluid,double* w,double* dw) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=count) return;
    constexpr double minimum=1e-4;
    T fraction=b ? b[k].mu0 : T(1);
    if(fluid) fluid[k]=fraction;
    w[k]=minimum+(1-minimum)*value(fraction);
    if(dw) dw[k]=(1-minimum)*tangent(fraction);
}

// Only used at the edge of the refined strip. Evaluate the neighbor's
// trace from the corresponding patch rather than assuming a uniform grid.
template<class T>
__device__ Vec<T> outside(Grid g,int c,int f,int l,int t,const Vec<T>* field) {
    auto face=g.face(c,f);
    int axis=f/2;
    if(face.piece==-1) return field[nodes*face.neighbor[0]+node(axis,l,t%3,t/3)];
    Vec<T> sum{};
    if(face.piece==4) {
        for(int q=0;q<4;q++) for(int i=0;i<9;i++)
            sum=sum+field[nodes*face.neighbor[q]+node(axis,l,i%3,i/3)]*toLarge(q,t,i);
    } else {
        for(int i=0;i<9;i++)
            sum=sum+field[nodes*face.neighbor[0]+node(axis,l,i%3,i/3)]*fromLarge(face.piece,t,i);
    }
    return sum;
}
template<class T>
__device__ Vec<T> centered(Grid g,int k,int a,const Vec<T>* field) {
    int c=k/27, l=k%27, i=coordinate(l,a), t=faceIndex(l,a), step=stride(a);
    double h=g.cells[c].h;
    if(i==1) {
        auto left=field[k-step]+outside(g,c,2*a,2,t,field);
        auto right=field[k+step]+outside(g,c,2*a+1,0,t,field);
        return (right-left)*(0.5/h);
    }
    int f=2*a+i/2, other=g.face(c,f).neighbor[0];
    double d=0.5*(h+g.cells[other].h);
    return (outside(g,c,f,1,t,field)-field[k+(1-i)*step])*((i-1)/d);
}
template<class T>
__global__ void blend(Grid g,const Boundary<T>* band,const Vec<T>* freeFlow,Vec<T>* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    const auto& b=band[k];
    if(value(b.mu0)==1 && tangent(b.mu0)==0) { out[k]=freeFlow[k]; return; }
    if(value(b.mu0)==0 && tangent(b.mu0)==0) { out[k]=b.wall; return; }
    auto dn=-b.gradient;
    for(int a=0;a<3;a++) dn=dn+centered(g,k,a,freeFlow)*b.normal[a];
    out[k]=b.wall+(freeFlow[k]-b.wall)*b.mu0+dn*b.mu1;
}
}
template<class T> void measure(Grid g,const Frame* frame,double epsilon,Boundary<T>* b) {
    geometry<<<blocks(g.count*nodes),threads>>>(g,frame,epsilon,b);
    gpu::check(cudaGetLastError(),"3D wall distance and normals");
}
template<class T> void mobility(Grid g,const Boundary<T>* b,T* fluid,double* w,double* dw) {
    coefficients<<<blocks(g.count*nodes),threads>>>(g.count*nodes,b,fluid,w,dw);
    gpu::check(cudaGetLastError(),"3D pressure mobility");
}
template<class T> void immerse(Grid g,const Boundary<T>* b,const Vec<T>* freeFlow,Vec<T>* immersed) {
    blend<<<blocks(g.count*nodes),threads>>>(g,b,freeFlow,immersed);
    gpu::check(cudaGetLastError(),"3D BDIM");
}
#define INSTANTIATE(T) \
template void measure(Grid,const Frame*,double,Boundary<T>*); \
template void mobility(Grid,const Boundary<T>*,T*,double*,double*); \
template void immerse(Grid,const Boundary<T>*,const Vec<T>*,Vec<T>*);
INSTANTIATE(double)
INSTANTIATE(Dual)
#undef INSTANTIATE
} // namespace diffibm::three
