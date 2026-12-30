#include "laplace_trace.cuh"
#include "quadrature.cuh"
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
constexpr int qCount=TriangleRule::count;
// One thread per entry of the largest transverse triangle (18*19/2).
constexpr int work=192;
enum class Mode { Scalar, Pair, Axial };
constexpr int packed(int n){return n*(n+1)/2;}
__device__ int at(int i,int j) {
    return i>=j ? i*(i+1)/2+j:j*(j+1)/2+i;
}

template<class T> struct Derivative {
    T ax,az,bx,bz;
    __device__ T product(Derivative b) const {
        return ax*b.ax+az*b.az+bx*b.bx+bz*b.bz;
    }
};

template<class T>
__device__ T power(T x,int n) {
    return n==0?T(1.):n==1?x:n==2?x*x:x*x*x;
}

// Two orthogonal chart directions across the extrusion. Components
// are represented in fixed tangent/normal axes at the chart origin.
template<class T>
__device__ Derivative<T> basis(const Mass<T>& a,Mode mode,int j,Vec<T> p) {
    auto l=a.lift;
    bool normal=j>=9;
    // Omit the constant across the section on unconstrained groups.
    int i=j%9+int(!a.wall);
    bool cubic=l.tangentialCubic() && i==8;
    int m=cubic?3:i%3;
    int k=cubic?0:i/3;
    T x=p.x,z=l.frame?l.factor(p):p.z;
    T v=power(x,m)*power(z,k);
    T dx=m?double(m)*power(x,m-1)*power(z,k):T(0.);
    T dz=k?double(k)*power(x,m)*power(z,k-1):T(0.);
    if(l.frame) {
        dx=dx+2.*l.b*p.x*dz;
        dz=dz*(1.+2.*l.a*p.z);
        if(mode==Mode::Pair) {
            T h=normal?z*z:z;
            T du=(normal?2.*z:T(1.))*v;
            T hx=dx*h+du*(2.*l.b*p.x);
            T hz=dz*h+du*(1.+2.*l.a*p.z);
            T c=1.+2.*l.a*p.z,d=l.frame->turn*p.x;
            T px=c*hx,pz=c*hz+2.*l.a*(h*v);
            T qx=d*hx+l.frame->turn*(h*v),qz=d*hz;
            return normal?Derivative<T>{qx,qz,px,pz}:Derivative<T>{px,pz,-qx,-qz};
        }
    }
    if(l.active()) {
        dx=dx*l.factor(p)+v*(2.*l.b*p.x);
        dz=dz*l.factor(p)+v*(1.+2.*l.a*p.z);
    }
    return {dx,dz,0.,0.};
}

// In-place symmetric elimination reduces (B,H) to (L^-1 B L^-T,I).
// No eigensolver or choice of a single eigenvector at repeated roots.
template<class T>
__device__ T bound(T* shared,int n,int* errors) {
    int k=threadIdx.x,size=n*(n+1)/2;
    T* h=shared;
    T* b=h+size;
    T* row=b+size;
    for(int p=0;p<n;p++) {
        if(k<n)row[k]=b[at(k,p)];
        T r=h[at(p,p)];
        if(!(value(r)>0.)) {
            if(!k)atomicAdd(errors,1);
            return T(0.);
        }
        T inv=1./root(r);
        __syncthreads();
        for(int t=k;t<n*n;t+=work) {
            int i=t/n,j=t-i*n;
            if(j>i || i<p)continue;
            T u=i>p?h[at(i,p)]/r:T(0.);
            T v=j>p?h[at(j,p)]/r:T(0.);
            int ij=at(i,j);
            if(j>p)h[ij]=h[ij]-u*h[at(j,p)];
            T a=b[ij]-u*row[j]-v*row[i]+u*v*row[p];
            b[ij]=a*(i==p?inv:T(1.))*(j==p?inv:T(1.));
        }
        __syncthreads();
    }
    // For A=L^-1 B L^-T, ||A^8||_F^(1/8) bounds its largest eigenvalue
    // from above, within n^(1/16), including at a repeated eigenvalue.
    for(int step=0;step<3;step++) {
        for(int t=k;t<n*n;t+=work) {
            int i=t/n,j=t-i*n;
            if(j>i)continue;
            T v=0.;
            for(int m=0;m<n;m++)v=v+b[at(i,m)]*b[at(j,m)];
            h[at(i,j)]=v;
        }
        __syncthreads();
        T* tmp=b;b=h;h=tmp;
    }
    if(!k) {
        T sum=0.;
        for(int i=0;i<n;i++)for(int j=0;j<=i;j++) {
            T a=b[at(i,j)];
            sum=sum+a*a*(i==j?1.:2.);
        }
        T limit=root(root(root(root(sum))));
        if(!(value(limit)>0.) || !isfinite(value(limit)) || !isfinite(tangent(limit)))atomicAdd(errors+1,1);
        row[0]=limit;
    }
    __syncthreads();
    T v=row[0];
    __syncthreads();
    return v;
}
// Assemble the gradient seminorm and normal traces in the same
// quadrature as the weak operator. Only non-prismatic aggregates
// require the three axial modes in the local generalized eigenproblem.
template<class T>
__device__ T build(const Space<T>& s,int c,Mode field,bool mixed,T* mem,int* status) {
    auto& m=s.domain;
    auto& a=s.mass[c];
    auto& g=m.groups[c];
    int axis=m.mesh.axis,tid=threadIdx.x;
    int d=field==Mode::Pair?18:field==Mode::Axial?9:a.wall?(a.lift.enriched()?9:6):8;
    int ay=value(a.chart.grad.e[1][axis])!=0.?1:axis;
    int ax=ay==0?1:0,az=ay==2?1:2;
    auto e=a.chart.grad.e;
    T sx=root(dot(e[ax],e[ax])),sz=root(dot(e[az],e[az]));
    int i=int(sqrt(2.*tid+.25)-.5),j=tid-i*(i+1)/2;
    T h[5]{},b[5]{};
    auto grads=reinterpret_cast<Derivative<T>*>(mem);
    T* weights=mem+8*d*4;
    int moments=mixed?5:1;
    for(int k=0;k<g.count;k++) {
        auto& piece=m.mesh.cells[m.member[g.first+k]];
        for(int l=0;l<piece.count;l++) {
            int id=piece.face[l];
            auto& f=m.mesh.faces[abs(id)-1];
            double nz=value(f.normal[axis])*(id>0?1.:-1.);
            bool volume=nz>.5;
            if(nz<-.5 || (!volume && (m.other(c,id)==-2 || f.boundary==Boundary::Lower ||
              f.boundary==Boundary::Upper || f.boundary==Boundary::Outflow)))continue;
            for(int patch=0;patch<f.tiles;patch++)for(int sub=0;sub<qCount;sub+=8) {
                __syncthreads();
                int r=tid%8,mode=tid/8;
                if(mode<d) {
                    auto q=f.samples[patch*qCount+sub+r];
                    auto x=q.x;
                    if(id<0)x=x-Vec<T>{f.shift.x,f.shift.y,f.shift.z};
                    auto p=a.chart.local(x);
                    auto drv=basis(a,field,mode,Vec<T>{p[ax],p[ay],p[az]});
                    T w=q.weight;
                    if(volume) {
                        w=w*piece.height;
                        drv={drv.ax*sx,drv.az*sz,drv.bx*sx,drv.bz*sz};
                    } else {
                        w=.5*w/faceMetric(a,q.normal);
                        T x1=dot(q.normal,e[ax]),x2=dot(q.normal,e[az]);
                        drv={drv.ax*x1+drv.az*x2,0.,drv.bx*x1+drv.bz*x2,0.};
                    }
                    grads[tid]=drv;
                    if(mode==0) {
                        weights[r]=w;
                        if(mixed) {
                            T half=volume?.5*piece.height*e[ay][axis]:T(0.);
                            T mid=p[ay]-half,h2=half*half,m2=mid*mid;
                            weights[r+8]=w*mid;
                            weights[r+16]=w*(m2+h2/3.);
                            weights[r+24]=w*(m2+h2)*mid;
                            weights[r+32]=w*(m2*m2+2.*h2*m2+.2*h2*h2);
                        }
                    }
                }
                __syncthreads();
                if(i<d) {
                    for(int q=0;q<8;q++) {
                        T v=grads[i*8+q].product(grads[j*8+q]);
                        for(int p=0;p<moments;p++) {
                            T term=v*weights[8*p+q];
                            if(volume)h[p]=h[p]+term;
                            else b[p]=b[p]+term;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    int nz=mixed?3:1,n=nz*d,size=n*(n+1)/2;
    if(i<d)for(int x=0;x<nz;x++)for(int y=0;y<nz;y++) {
        if(i==j && x<y)continue;
        int t=at(nz*i+x,nz*j+y);
        mem[t]=h[x+y];
        mem[size+t]=b[x+y];
    }
    __syncthreads();
    return bound(mem,n,status);
}

template<class T>
__global__ void setup(const Space<T> s,TraceBound<T>* data,int* status) {
    int c=blockIdx.x,k=threadIdx.x;
    auto& a=s.mass[c];
    auto& m=s.domain;
    auto& g=m.groups[c];
    auto& cell=m.mesh.cells[g.root];
    int axis=m.mesh.axis;
    bool mixed=false;
    double h=cell.height;
    for(int i=0;i<g.count;i++) {
        auto& b=m.mesh.cells[m.member[g.first+i]];
        h=fmin(h,b.height);
        mixed|=fabs(cell.height-b.height)>h*1.e-10 ||
            fabs(value(cell.centre[axis]-b.centre[axis]))>h*1.e-10;
    }
    // The sum of the two endpoint traces for a linear derivative
    // is bounded by 6/h times its squared integral. For an uncut Q2
    // box faceMetric is 2/h, giving transverse coefficient 3/2.
    T limit=1.5;
    extern __shared__ double storage[];
    auto mem=reinterpret_cast<T*>(storage);
    if(!a.rectangular) {
        if(a.lift.frame) {
            T x=build(s,c,Mode::Pair,mixed,mem,status);
            T y=build(s,c,Mode::Axial,mixed,mem,status);
            limit=value(x)>value(y)?x:y;
        } else limit=build(s,c,Mode::Scalar,mixed,mem,status);
    }
    if(!k)data[c]={limit,3./h};
}
} // namespace

template<class T>
void traceBounds(Space<T> s,TraceBound<T>* data) {
    if(s.domain.mesh.axis<0)throw std::invalid_argument("trace bound expects ring cuts");
    gpu::DeviceArray<int> count(2);
    count.fillBytes(0);
    constexpr int storage=packed(54)*2+54;
    static_assert(storage*sizeof(T)<=48*1024);
    setup<<<s.domain.count,work,storage*sizeof(T)>>>(s,data,count.data());
    gpu::check(cudaGetLastError(),"viscous trace norm");
    auto a=count.download();
    if(a[0])throw std::runtime_error("singular transverse gradient block");
    if(a[1])throw std::runtime_error("invalid normal derivative trace bound");
}
template void traceBounds(Space<double>,TraceBound<double>*);
template void traceBounds(Space<Dual>,TraceBound<Dual>*);

} // namespace arborflow::three::sharp
