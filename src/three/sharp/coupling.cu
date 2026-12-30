#include "coupling.cuh"
#include "quadrature.cuh"
#include <cub/device/device_scan.cuh>
#include <type_traits>
#include <climits>
#include <stdexcept>

namespace arborflow::three::sharp {
template<class T>
void fitPressure(Space<T> s,const int* start,const Link* links,Weights<T>* w);
namespace {
template<class T,bool fill>
__global__ void incidence(Partition<T> m,int* count,const int* start,Link* links,int* reverse) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=m.count)return;
    auto& a=m.groups[c];
    int pos=1;
    if constexpr(fill) {
        pos=start[c];
        links[pos]={c,0,pos};
        ++pos;
    }
    for(int j=0;j<a.count;j++) {
        auto& b=m.mesh.cells[m.member[a.first+j]];
        for(int k=0;k<b.count;k++) {
            int f=b.face[k],peer=m.other(c,f);
            if(peer<0)continue;
            if constexpr(fill) {
                links[pos]={peer,f,-1};
                reverse[2*(abs(f)-1)+(f<0)]=pos;
            }
            ++pos;
        }
    }
    if constexpr(!fill)count[c]=pos;
}

__global__ void pairLinks(int n,Link* links,const int* reverse) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=n || !links[row].incidence)return;
    int f=links[row].incidence;
    links[row].reverse=reverse[2*(abs(f)-1)+(f>0)];
}

template<class T>
__device__ T monomial(int i,Vec<T> a) {
    T x=1.;
    if(i%3)x=a.x;
    if(i%3==2)x=x*a.x;
    if(i/3%3)x=x*a.y;
    if(i/3%3==2)x=x*a.y;
    if(i>=9)x=x*a.z;
    if(i>=18)x=x*a.z;
    if(i>=27)x=x*a.z;
    return x;
}

template<class T>
__device__ T linear(int i,Vec<T> a) {
    T x=1.;
    if(i&1)x=a.x;
    if(i&2)x=x*a.y;
    if(i&4)x=x*a.z;
    return x;
}

// 6 by 6 on a triangle integrates degree ten products including
// cubic normal modes times trilinear pressures in different frames.
constexpr int nq=36;
template<int N,class T>
__device__ void samples(int i,T* tab,const Facet<T>& f,bool right,int tri,
                        const Chart<T>& local,const Chart<T>& peer) {
    constexpr double x[]={.033765242898423975,.16939530676686776,.38069040695840155,
                          .6193095930415985,.8306046932331322,.966234757101576};
    constexpr double w[]={.08566224618958517,.18038078652406930,.23395696728634552,
                          .23395696728634552,.18038078652406930,.08566224618958517};
    int a=i%6,b=i/6;
    auto origin=f.vertex(0,right);
    auto u=f.vertex(tri-1,right)-origin,v=f.vertex(tri,right)-origin;
    auto pt=origin+u*x[a]+v*((1.-x[a])*x[b]);
    auto here=local.local(pt),other=peer.local(pt+(f.vertex(0,!right)-origin));
    T weight=dot(f.normal,cross(u,v))*(.5*(1.-x[a])*w[a]*w[b]);
    for(int k=0;k<36;k++)tab[nq*k+i]=monomial(k,here)*weight;
    for(int k=0;k<N;k++) {
        if constexpr(N==np) {
            tab[(36+k)*nq+i]=linear(k,here);
            tab[(36+N+k)*nq+i]=linear(k,other);
        } else {
            tab[(36+k)*nq+i]=here[k]*here[k];
            tab[(36+N+k)*nq+i]=other[k]*other[k];
        }
    }
}

// Use a common trace with pointwise normals on curved patches. A batch
// of 32 fits the shared buffer used for planar pressure integration.
template<int N,class T>
__device__ void curvedTrace(const Mass<T>& a,const Chart<T>& peer,const Facet<T>& f,
                            T* tab,bool right,bool active,Vec<T>& self,Vec<T>& other) {
    constexpr int batch=32;
    int i=threadIdx.x,j=i/nodes,k=i%nodes;
    Vec<T> shift{f.shift.x,f.shift.y,f.shift.z};
    for(int offset=0;offset<f.tiles*TriangleRule::count;offset+=batch) {
        if(i<batch) {
            auto q=f.samples[offset+i];
            auto x=a.chart.local(right?q.x-shift:q.x);
            auto y=peer.local(right?q.x:q.x-shift);
            auto n=q.normal*(f.boundary==Boundary::Outflow ? 1. : right ? -.5:.5);
            if(a.lift.frame) {
                auto d=a.lift.frame->turn;
                n=a.lift.frame->at(1.+2.*a.lift.a*x.z,d*x.x).project(n);
                n.z=n.z*a.lift.factor(x);
            }
            auto coordinate=x;
            if(a.lift.frame)coordinate.z=a.lift.factor(x);
            for(int h=0;h<nodes;h++) {
                T phi=monomial(h-(h>=9 && a.lift.skipsConstant()?9:0),coordinate);
                if(a.lift.cubicTrace(h))phi=monomial(h-18,x)*x.x;
                if(a.lift.active())phi=phi*a.lift.factor(x);
                tab[h*batch+i]=phi*q.weight;
            }
            for(int h=0;h<3;h++)tab[(nodes+h)*batch+i]=n[h];
            for(int h=0;h<N;h++) {
                if constexpr(N==np) {
                    tab[(30+h)*batch+i]=linear(h,x);
                    tab[(30+N+h)*batch+i]=linear(h,y);
                } else {
                    tab[(30+h)*batch+i]=x[h]*x[h];
                    tab[(30+N+h)*batch+i]=y[h]*y[h];
                }
            }
        }
        __syncthreads();
        if(active)for(int q=0;q<batch;q++) {
            Vec<T> n{tab[27*batch+q],tab[28*batch+q],tab[29*batch+q]};
            auto w=n*tab[k*batch+q];
            self=self-w*tab[(30+j)*batch+q];
            other=other+w*tab[(30+N+j)*batch+q];
        }
        __syncthreads();
    }
}

template<class T,int N>
__global__ void assemble(Space<T> s,const int* start,const Link* links,Block<T,N>* blocks) {
    int c=blockIdx.x,i=threadIdx.x,k=i%nodes,j=i/nodes;
    auto& a=s.mass[c];
    auto& frame=*s.frame;
    bool active=j<N && k>=a.first();
    Vec<T> self{};
    if(active) {
        int exp=(j&1)+5*((j>>1)&1)+25*(j>>2);
        for(int d=0;d<3;d++)if(N==np ? bool(j&(1<<d)):j==d) {
            int axis=d==0 ? 1:d==1 ? 5:25;
            int p=N==np ? exp-axis:axis;
            auto vector=frame.project(a.chart.grad.e[d])*(N==np?1.:2.);
            self=self+a.testSource(k,vector,p);
        }
    }
    extern __shared__ double storage[];
    auto tab=reinterpret_cast<T*>(storage);
    for(int pos=start[c]+1;pos<start[c+1];pos++) {
        auto r=links[pos];
        int id=r.incidence;
        auto& f=s.domain.mesh.faces[abs(id)-1];
        if(f.tiles) {
            Vec<T> other{};
            curvedTrace<N>(a,s.mass[r.peer].chart,f,tab,id<0,active,self,other);
            if(j<N)blocks[pos].a[j][k]=other;
            continue;
        }
        auto normal=frame.project(f.normal)*(id>0?1.:-1.);
        T here=0.,there=0.,hereN=0.,thereN=0.;
        for(int tri=2;tri<f.polygon.count;tri++) {
            if(i<nq)samples<N>(i,tab,f,id<0,tri,a.chart,s.mass[r.peer].chart);
            __syncthreads();
            if(active)for(int q=0;q<nq;q++) {
                T left=tab[(36+j)*nq+q],right=tab[(36+N+j)*nq+q];
                here=here+tab[k*nq+q]*left;
                there=there+tab[k*nq+q]*right;
                if(a.cubic) {
                    hereN=hereN+tab[(k+9)*nq+q]*left;
                    thereN=thereN+tab[(k+9)*nq+q]*right;
                }
            }
            __syncthreads();
        }
        if(j<N) {
            for(int b=0;b<3;b++)self[b]=self[b]-normal[b]*(a.cubic && b==2 ? hereN:here);
            blocks[pos].a[j][k]={normal.x*there,normal.y*there,normal.z*(a.cubic?thereN:there)};
        }
    }
    // On a traction boundary the normal velocity is an unknown. Its
    // full boundary term belongs to both K and the transpose, not b.
    if(s.domain.mesh.open) {
        auto& group=s.domain.groups[c];
        for(int h=0;h<group.count;h++) {
            auto& cell=s.domain.mesh.cells[s.domain.member[group.first+h]];
            for(int t=0;t<cell.count;t++) {
                auto& f=s.domain.mesh.faces[abs(cell.face[t])-1];
                if(f.boundary==Boundary::Outflow) {
                    Vec<T> unused{};
                    curvedTrace<N>(a,a.chart,f,tab,false,active,self,unused);
                }
            }
        }
    }
    if(j<N)blocks[start[c]].a[j][k]=self;
}

template<class T,int N>
__global__ void whiten(int count,const int* start,const Mass<T>* mass,Block<T,N>* blocks,bool open) {
    int c=blockIdx.x,i=threadIdx.x,k=i%nodes,j=i/nodes;
    if(c>=count)return;
    auto& a=mass[c];
    extern __shared__ double storage[];
    auto data=reinterpret_cast<Vec<T>*>(storage);
    for(int pos=start[c];pos<start[c+1];pos++) {
        if(j<N)data[i]=blocks[pos].a[j][k];
        __syncthreads();
        if(j<N) {
            Vec<T> y{};
            for(int b=a.first();b<=k;b++) {
                auto v=data[j*nodes+b];
                T h=a.inverse(k,b,0);
                y.x=y.x+h*v.x; y.y=y.y+(a.lift.frame?a.inverse(k,b,1):h)*v.y;
                y.z=y.z+a.inverse(k,b,2)*v.z;
            }
            blocks[pos].a[j][k]=y;
        }
        __syncthreads();
    }
    // The diagonal constant column is fixed by the exact pressure gauge.
    // This avoids subtracting ill-scaled face integrals after whitening.
    if(!open && N==np && !j) {
        Vec<T> v{};
        for(int pos=start[c]+1;pos<start[c+1];pos++)v=v-blocks[pos].a[0][k];
        blocks[start[c]].a[0][k]=v;
    }
}

template<class T>
__global__ void centreSquares(Space<T> s,const Link* links,const Block<T>* base,Block<T,3>* extra) {
    int r=blockIdx.x,i=threadIdx.x;
    if(i>=nodes*3)return;
    int c=links[r].peer,j=i/nodes,k=i%nodes;
    auto m=s.mass[c].chart.local(s.domain.groups[c].centre);
    auto& a=extra[r].a[j][k];
    a=a-base[r].a[1<<j][k]*(2.*m[j]);
}

template<class V,class T>
__device__ Vec<V> column(Vec<T> x) {
    if constexpr(std::is_same_v<V,double>)return value(x);
    else return x;
}

template<int N,class T,class V>
__global__ void forward(Coupling<T> g,const V* q,Vec<V>* out) {
    int c=blockIdx.x*4+threadIdx.x/32,i=threadIdx.x%32;
    if(c>=g.space.domain.count || i>=nodes)return;
    Vec<V> v{};
    for(int pos=g.start[c];pos<g.start[c+1];pos++) {
        int peer=g.link[pos].peer;
        for(int j=0;j<np;j++)
            v=v+column<V>(g.block[pos].a[j][i])*q[peer*N+j];
        if constexpr(N==extended)for(int j=0;j<3;j++)
            v=v+column<V>(g.square[pos].a[j][i])*q[peer*N+np+j];
    }
    out[c*nodes+i]=v;
}

template<class T>
__device__ T sumLane(T x) {
    if constexpr(std::is_same_v<T,double>) {
        for(int j=16;j;j/=2)x+=__shfl_down_sync(0xffffffff,x,j);
        return x;
    } else return {sumLane(x.v),sumLane(x.d)};
}

template<int N,class T,class V>
__global__ void transpose(Coupling<T> g,const Vec<V>* u,V* out) {
    int c=blockIdx.x,j=threadIdx.x/32,k=threadIdx.x%32;
    V v=0.;
    if(k<nodes)for(int row=g.start[c];row<g.start[c+1];row++) {
        auto ref=g.link[row];
        auto col=column<V>(j<np ? g.block[ref.reverse].a[j][k]:g.square[ref.reverse].a[j-np][k]);
        v=v+dot(col,u[ref.peer*nodes+k]);
    }
    v=sumLane(v);
    if(!k)out[c*N+j]=v;
}
}

template<class T>
Coupling<T> Gradient<T>::build(Space<T> space,bool quadratic) {
    int n=space.domain.count;
    if(n<1 || n>INT_MAX/64 || 2LL*space.domain.mesh.faceCount+n>INT_MAX-256)throw std::invalid_argument("coupling size");
    count_.resizeDiscard(n+1); start_.resizeDiscard(n+1);
    count_.fillBytes(0);
    incidence<T,false><<<blocks(n),threads>>>(space.domain,count_.data(),nullptr,nullptr,nullptr);
    size_t bytes=0;
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,count_.data(),start_.data(),n+1),"count blocks");
    temp_.resizeDiscard(bytes);
    gpu::check(cub::DeviceScan::ExclusiveSum(temp_.data(),bytes,count_.data(),start_.data(),n+1),"scan blocks");
    int rows;
    gpu::check(cudaMemcpy(&rows,start_.data()+n,sizeof(int),cudaMemcpyDeviceToHost),"coupling rows");
    link_.resizeDiscard(rows);block_.resizeDiscard(rows);
    reverse_.resizeDiscard(2*space.domain.mesh.faceCount);
    incidence<T,true><<<blocks(n),threads>>>(space.domain,nullptr,start_.data(),link_.data(),reverse_.data());
    pairLinks<<<blocks(rows),threads>>>(rows,link_.data(),reverse_.data());
    assemble<<<n,224,52*nq*sizeof(T)>>>(space,start_.data(),link_.data(),block_.data());
    whiten<<<n,224,nodes*np*sizeof(Vec<T>)>>>(n,start_.data(),space.mass,block_.data(),space.domain.mesh.open);
    Coupling<T> op{space,start_.data(),link_.data(),block_.data(),rows};
    if(quadratic) {
        square_.resizeDiscard(rows);recovery_.resizeDiscard(rows);
        assemble<<<n,96,42*nq*sizeof(T)>>>(space,start_.data(),link_.data(),square_.data());
        whiten<<<n,96,nodes*3*sizeof(Vec<T>)>>>(n,start_.data(),space.mass,square_.data(),space.domain.mesh.open);
        centreSquares<<<rows,96>>>(space,link_.data(),block_.data(),square_.data());
        fitPressure(space,start_.data(),link_.data(),recovery_.data());
        op.square=square_.data();op.recovery=recovery_.data();
    }
    gpu::check(cudaGetLastError(),"assemble DG pressure action");
    return op;
}

template<class T,class V>
void gradient(Coupling<T> op,const V* p,Vec<V>* g,V* scratch) {
    int n=op.space.domain.count;
    if(op.square) {
        gpu::DeviceArray<V> tmp(scratch?0:extended*n);
        if(!scratch)scratch=tmp.data();
        expandPressure(op,p,scratch);
        forward<extended><<<(n+3)/4,128>>>(op,scratch,g);
    } else forward<np><<<(n+3)/4,128>>>(op,p,g);
    gpu::check(cudaGetLastError(),"sharp pressure gradient");
}
template<class T,class V>
void divergence(Coupling<T> op,const Vec<V>* u,V* b,V* scratch) {
    int n=op.space.domain.count;
    if(op.square) {
        gpu::DeviceArray<V> tmp(scratch?0:extended*n);
        if(!scratch)scratch=tmp.data();
        transpose<extended><<<n,extended*32>>>(op,u,scratch);
        restrictPressure(op,scratch,b);
    } else transpose<np><<<n,np*32>>>(op,u,b);
    gpu::check(cudaGetLastError(),"sharp negative divergence");
}

template class Gradient<double>;
template class Gradient<Dual>;
#define SHARP_APPLY(T,V) \
template void gradient(Coupling<T>,const V*,Vec<V>*,V*); \
template void divergence(Coupling<T>,const Vec<V>*,V*,V*);
SHARP_APPLY(double,double)
SHARP_APPLY(Dual,double)
SHARP_APPLY(Dual,Dual)
#undef SHARP_APPLY
} // namespace arborflow::three::sharp
