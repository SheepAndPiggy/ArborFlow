#include "poisson.cuh"
#include "lines.cuh"
#include <cufft.h>
#include <stdexcept>
#include <string>

namespace arborflow::three::resolved {
namespace {
using namespace lines;
using Complex=cufftDoubleComplex;
__device__ Complex add(Complex a,Complex b) {return {a.x+b.x,a.y+b.y};}
__device__ Complex sub(Complex a,Complex b) {return {a.x-b.x,a.y-b.y};}
__device__ Complex times(Complex a,double b) {return {a.x*b,a.y*b};}
__device__ Complex mul(Complex a,Complex b) {return {a.x*b.x-a.y*b.y,a.y*b.x+a.x*b.y};}

void check(cufftResult result,const char* operation) {
    if(result!=CUFFT_SUCCESS)
        throw std::runtime_error(std::string(operation)+" cuFFT error "+std::to_string(int(result)));
}
struct Plan {
    cufftHandle handle{};
    ~Plan() {if(handle)cufftDestroy(handle);}
    void init(Family f) {
        int dims[2]={f.nz,f.nx};
        check(cufftPlanMany(&handle,2,dims,nullptr,1,f.plane(),nullptr,1,f.plane(),
                            CUFFT_Z2Z,16*f.count),"channel transform");
    }
    void apply(Complex* data,int dir) {
        check(cufftExecZ2Z(handle,data,data,dir),"channel FFT");
    }
    size_t bytes() const {
        size_t n;
        check(cufftGetSize(handle,&n),"channel plan size");
        return n;
    }
};
__global__ void waves(Family f) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<f.nx) f.x[k]=wave(k,f.nx,f.fine);
    if(k<f.nz) f.z[k]=wave(k,f.nz,f.fine);
}
__global__ void prepare(Family f,Family c,unsigned* error) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    double hf=f.height(f.count-1);
    if(k<f.lines()) factor(f,hf,k,error);
    if(k<c.lines()) factor(c,hf,k,error);
}
__global__ void couple(Family f,Family c,Inverse* inv,unsigned* error) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(error[0]) return;
    if(k<2*c.plane()) inv[k]=interfaceInverse(f,c,k%c.plane(),k/c.plane(),error+1);
}

// One thread per lower-half cell. The top is reflected; a linear
// pressure coefficient in y changes sign. Both parities are stored.
__global__ void pack(Family f,const Pressure* b,Complex* a) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int n=f.plane(),j=k/n;
    if(j>=f.count) return;
    auto& l=f.layers[f.firstLayer+j];
    int row=l.first+k%n;
    double fac=.5/(n*l.h.x*l.h.z);
    for(int i=0;i<8;i++) {
        int t=(i&1)+((i&4)>>1),y=(i>>1)&1;
        double lo=b[row].v[i],hi=b[row+f.count*n].v[i]*(y ? -1. : 1.);
        int out=(16*j+8*y+t)*n+k%n;
        a[out]={(lo+hi)*fac,0.};
        a[out+4*n]={(lo-hi)*fac,0.};
    }
}
__global__ void unpack(Family f,const Complex* a,Pressure* q) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int n=f.plane(),j=k/n;
    if(j>=f.count)return;
    int row=f.layers[f.firstLayer+j].first+k%n;
    for(int i=0;i<8;i++) {
        int t=(i&1)+((i&4)>>1),y=(i>>1)&1;
        int in=(16*j+8*y+t)*n+k%n;
        double even=a[in].x,odd=a[in+4*n].x;
        q[row].v[i]=even+odd;
        q[row+f.count*n].v[i]=(y ? -1. : 1.)*(even-odd);
    }
}
template<bool forward>
__device__ void rotate(Complex& x,Complex& y,Rotation r) {
    double c=r.cosine,s=r.sine;
    if constexpr(forward) {
        Complex t{y.y,-y.x};
        y=sub(times(t,c),times(x,s));
        x=add(times(x,c),times(t,s));
    } else {
        Complex t=add(times(y,c),times(x,s));
        x=sub(times(x,c),times(y,s));
        y={-t.y,t.x};
    }
}
template<bool forward>
__global__ void diagonalize(Family f,Complex* a) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int n=f.plane(),j=k/n,p=k%n;
    if(j>=4*f.count)return;
    auto x=f.x[p%f.nx],z=f.z[p/f.nx];
    Complex phase{z.cosine*x.cosine-z.sine*x.sine,
                  (z.sine*x.cosine+z.cosine*x.sine)*(forward?-1:1)};
    Complex v[4];
    for(int t=0;t<4;t++) v[t]=a[(4*j+t)*n+p];
    rotate<forward>(v[0],v[1],x.rotation); rotate<forward>(v[2],v[3],x.rotation);
    rotate<forward>(v[0],v[2],z.rotation); rotate<forward>(v[1],v[3],z.rotation);
    for(int t=0;t<4;t++) a[(4*j+t)*n+p]=mul(v[t],phase);
}

struct Pair2 {Complex x,y;};
__device__ Pair2 multiply(Matrix m,Pair2 v) {
    return {add(times(v.x,m.a),times(v.y,m.b)),add(times(v.x,m.c),times(v.y,m.d))};
}
__device__ Pair2 plus(Pair2 a,Pair2 b) {return {add(a.x,b.x),add(a.y,b.y)};}
__device__ Pair2 read(const Complex* a,int i,int n) {return {a[i],a[i+n]};}
__device__ void write(Complex* a,int i,int n,Pair2 v) {a[i]=v.x;a[i+n]=v.y;}

__global__ void down(Family f,Complex* a) {
    int k=blockIdx.x*blockDim.x+threadIdx.x,n=f.lines();
    if(k>=n) return;
    Pair2 b{};
    for(int j=0;j<f.count;j++) {
        auto r=f.factors[j*n+k];
        b=plus(b,read(a,2*j*n+k,n));
        write(a,2*j*n+k,n,multiply(r.inverse,b));
        b=multiply(r.gain.transpose(),b);
    }
}
__global__ void up(Family f,Complex* a) {
    int k=blockIdx.x*blockDim.x+threadIdx.x,n=f.lines();
    if(k>=n) return;
    auto q=read(a,2*(f.count-1)*n+k,n);
    for(int j=f.count-2;j>=0;j--) {
        q=plus(read(a,2*j*n+k,n),multiply(f.factors[j*n+k].gain,q));
        write(a,2*j*n+k,n,q);
    }
}
__device__ Complex trace(Pair2 v,double scale) {
    // Coarse trace includes the common normal mass fraction.
    return scale<0 ? times(sub(v.x,times(v.y,2.*rt3/3.)),-scale) :
                      times(add(times(v.x,6.),times(v.y,4*rt3)),-scale);
}
__device__ void adjust(Family f,Complex* a,int i,Complex r) {
    auto e=f.end[i];
    a[i]=add(a[i],times(r,e.x));
    a[i+f.lines()]=add(a[i+f.lines()],times(r,e.y));
}
__global__ void match(Family f,Family c,const Inverse* inverse,Complex* fine,Complex* core) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=2*c.plane()) return;
    int wave=k%c.plane(),parity=k/c.plane();
    auto endF=fine+2*(f.count-1)*f.lines(),endC=core+2*(c.count-1)*c.lines();
    double ih=1./f.height(f.count-1);
    double b=1./(1.+ih*c.height(c.count-1));
    Complex rhs[4],t[4]{};
    for(int i=0;i<4;i++) {
        int id=wave+(4*parity+i)*c.plane();
        rhs[i]=times(trace(read(endC,id,c.lines()),-b),1./c.end[id].compliance);
    }
    #pragma unroll 1
    for(int j=0;j<16;j++) {
        auto r=transfer(f,wave,parity,j);
        Complex v=trace(read(endF,r.fine,f.lines()),ih);
        for(int i=0;i<4;i++) rhs[i]=sub(rhs[i],times(v,r.p[i]));
    }
    for(int i=0;i<4;i++) {
        for(int j=0;j<4;j++) t[i]=add(t[i],times(rhs[j],inverse[k].v[i][j]));
        int id=wave+(4*parity+i)*c.plane();
        auto diff=sub(t[i],trace(read(endC,id,c.lines()),-b));
        adjust(c,endC,id,times(diff,1./c.end[id].compliance));
    }
    #pragma unroll 1
    for(int j=0;j<16;j++) {
        auto r=transfer(f,wave,parity,j);
        Complex v{};
        for(int i=0;i<4;i++) v=sub(v,times(t[i],r.p[i]));
        adjust(f,endF,r.fine,v);
    }
}

struct Region {
    Plan plan;
    gpu::DeviceArray<Complex> data;
    gpu::DeviceArray<Wave> wx,wz;
    gpu::DeviceArray<Factor> factor;
    gpu::DeviceArray<End> end;
    Family f{};
    void init(Mesh mesh,bool fine) {
        auto l=mesh.layout;
        int nx=l.nx*(1+fine),nz=l.nz*(1+fine);
        int count=fine ? l.fineLayers() : l.core,n=nx*nz*8;
        data.resizeDiscard(2*n*count);
        wx.resizeDiscard(nx);wz.resizeDiscard(nz);
        factor.resizeDiscard(n*count);
        end.resizeDiscard(n);
        f={nx,nz,count,fine?0:2*l.fineLayers(),mesh.layers,fine,wx.data(),wz.data(),factor.data(),end.data()};
        plan.init(f);
        waves<<<blocks(std::max(nx,nz)),threads>>>(f);
    }
    void condense(const Pressure* rhs) {
        int m=f.count*f.plane();
        pack<<<blocks(m),threads>>>(f,rhs,data.data());
        plan.apply(data.data(),CUFFT_FORWARD);
        diagonalize<true><<<blocks(4*m),threads>>>(f,data.data());
        down<<<blocks(f.lines()),threads>>>(f,data.data());
    }
    void recover(Pressure* q) {
        int m=f.count*f.plane();
        up<<<blocks(f.lines()),threads>>>(f,data.data());
        diagonalize<false><<<blocks(4*m),threads>>>(f,data.data());
        plan.apply(data.data(),CUFFT_INVERSE);
        unpack<<<blocks(m),threads>>>(f,data.data(),q);
    }
    size_t bytes() const {
        return data.size()*sizeof(Complex)+factor.size()*sizeof(Factor)+
               end.size()*sizeof(End)+(wx.size()+wz.size())*sizeof(Wave)+plan.bytes();
    }
};
}
struct Poisson::Impl {
    Region fine,core;
    gpu::DeviceArray<Inverse> inv;
    int count;
    explicit Impl(Mesh m) : inv(2*m.layout.plane()),count(int(inv.size())) {
        fine.init(m,true);
        core.init(m,false);
        gpu::DeviceArray<unsigned> errors(2);
        errors.fillBytes(0);
        prepare<<<blocks(fine.f.lines()),threads>>>(fine.f,core.f,errors.data());
        couple<<<blocks(count),threads>>>(fine.f,core.f,inv.data(),errors.data());
        gpu::check(cudaGetLastError(),"channel factorization");
        auto flags=errors.download();
        if(flags[0] || flags[1]) throw std::runtime_error("channel pressure pivot failure");
    }
};
Poisson::Poisson(Mesh m):impl_(std::make_unique<Impl>(m)) {}
Poisson::~Poisson()=default;
void Poisson::solve(const Pressure* rhs,Pressure* solution) {
    auto& s=*impl_;
    s.fine.condense(rhs);
    s.core.condense(rhs);
    match<<<blocks(s.count),threads>>>(s.fine.f,s.core.f,s.inv.data(),s.fine.data.data(),s.core.data.data());
    s.fine.recover(solution);
    s.core.recover(solution);
    gpu::check(cudaGetLastError(),"channel pressure solve");
}
size_t Poisson::bytes() const {
    return impl_->fine.bytes()+impl_->core.bytes()+sizeof(Inverse)*impl_->inv.size();
}
} // namespace arborflow::three::resolved
