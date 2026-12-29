#pragma once
#include "coupling.cuh"
#include "quadrature.cuh"

namespace arborflow::three::sharp::weak {

// Moment of scalar test functions times vector sources, plus the
// derivative of the test function contracted with three vector fluxes.
// mean multiplies the cell average of the test, not its point value.
template<class T> struct Term {
    Vec<T> x,source,flux[3],mean;
    T prescribed;
    __device__ void weight(T w,bool cubic,CurvedWall<T> lift={}) {
        if(lift.active()) {
            T h=lift.factor(x);
            source=source*h+flux[0]*(2.*lift.b*x.x)+flux[2]*(1.+2.*lift.a*x.z);
            for(auto& v:flux)v=v*h;
        } else if(cubic) {
            source.z=source.z*x.z+flux[2].z;
            for(auto& v:flux)v.z=v.z*x.z;
        }
        source=source*w;
        for(auto& v:flux)v=v*w;
        mean=mean*w;
        prescribed=prescribed*w;
    }
};

template<class T> struct Moments {
    Vec<T> v[nodes+1];
    T prescribed[extended];
};

template<class T>
__device__ T power(T x,int n) {
    return n==2 ? x*x : n==1 ? x : T(1.);
}
template<class T>
__device__ T derivative(T x,int n) {
    return n==2 ? x*2. : T(double(n));
}

constexpr int nq=TriangleRule::count;

// Two warps per incidence. Each lane contracts a test mode against
// half the samples. The last lane in use accumulates the mean term.
template<class T> struct Sum {
    Vec<T> v{};
    T b{};
    template<bool loadOnly=false,bool integrateMean=false>
    __device__ void add(Term<T>* samples,const Term<T>& term,bool lift=false) {
        int i=threadIdx.x,k=i%32;
        samples[i]=term;
        __syncthreads();
        if(k<=nodes) {
            int x=k%3,y=k/3%3,z=k/9-int(lift && k>=9);
            #pragma unroll 1
            for(int j=i-k;j<i-k+32;j++) {
                auto& q=samples[j];
                auto p=q.x;
                if(k==nodes) {
                    if constexpr(!loadOnly || integrateMean)v=v+q.mean;
                    continue;
                }
                T a=power(p.x,x),c=power(p.y,y),d=power(p.z,z);
                v=v+q.source*(a*c*d);
                if constexpr(!loadOnly) {
                    v=v+q.flux[0]*(derivative(p.x,x)*c*d)
                       +q.flux[1]*(a*derivative(p.y,y)*d)
                       +q.flux[2]*(a*c*derivative(p.z,z));
                }
                if(k<np) {
                    T h=q.prescribed;
                    if(k&1)h=h*p.x;
                    if(k&2)h=h*p.y;
                    if(k&4)h=h*p.z;
                    b=b+h;
                } else if(k<extended) {
                    T xi=p[k-np];
                    b=b+q.prescribed*xi*xi;
                }
            }
        }
        __syncthreads();
    }
    template<bool append>
    __device__ void store(Moments<T>& out,Term<T>* tmp) const {
        int i=threadIdx.x,k=i%32;
        if(i>=32) {
            tmp[k].source=v;
            tmp[k].prescribed=b;
        }
        __syncthreads();
        if(i<=nodes) {
            auto value=v+tmp[i].source;
            if constexpr(append)value=value+out.v[i];
            out.v[i]=value;
        }
        if(i<extended) {
            T value=b+tmp[i].prescribed;
            if constexpr(append)value=value+out.prescribed[i];
            out.prescribed[i]=value;
        }
        __syncthreads();
    }
};

// Sum all the physical pieces, including internal volume pyramids in
// nonconvex aggregates. Map the resulting weak moments by L^{-1}.
template<class T>
__global__ void collect(Space<T> s,const Moments<T>* data,Vec<T>* rhs,T* prescribed,int width) {
    int c=blockIdx.x,k=threadIdx.x;
    auto& m=s.domain;
    auto& g=m.groups[c];
    auto& a=s.mass[c];
    Vec<T> v{};
    T b=0.;
    for(int j=0;j<g.count;j++) {
        auto& cell=m.mesh.cells[m.member[g.first+j]];
        for(int r=0;r<cell.count;r++) {
            int id=cell.face[r];
            auto& q=data[2*(abs(id)-1)+(id<0)];
            if(rhs && k<=nodes)v=v+q.v[k];
            if(k<width)b=b+q.prescribed[k];
        }
    }
    if(k<width)prescribed[c*width+k]=b;
    __syncwarp();
    if(k>=np && k<width) {
        auto centre=a.chart.local(g.centre);
        prescribed[c*width+k]=b-2.*centre[k-np]*prescribed[c*width+(1<<(k-np))];
    }
    if(!rhs)return;
    extern __shared__ double buf[];
    auto raw=reinterpret_cast<Vec<T>*>(buf);
    raw[k]=v;
    __syncwarp();
    if(k<nodes) {
        Vec<T> x{};
        for(int j=a.first();j<=k;j++) {
            #pragma unroll
            for(int d=0;d<3;d++) {
                T r=raw[j][d]+raw[nodes][d]*(a.testMoment(j,d)/g.volume);
                x[d]=x[d]+a.inverse(k,j,d)*r;
            }
        }
        rhs[c*nodes+k]=x;
    }
}

} // namespace arborflow::three::sharp::weak
