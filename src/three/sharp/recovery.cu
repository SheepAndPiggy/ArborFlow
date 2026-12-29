#include "coupling.cuh"

namespace arborflow::three::sharp {
namespace {
// Difference of physical volume centroids, in this cell's chart. Wall
// origins can all lie on one plane even when the centroids do not.
template<class T>
__device__ Vec<T> offset(Space<T> s,int c,Link edge,T& weight) {
    auto& f=s.domain.mesh.faces[abs(edge.incidence)-1];
    auto x=s.domain.groups[edge.peer].centre;
    for(int j=0;j<3;j++)x[j]=x[j]+(edge.incidence>0 ? f.shift[j]:-f.shift[j]);
    auto displacement=x-s.domain.groups[c].centre;
    T distance2=dot(displacement,displacement);
    weight=value(distance2)>0. ? f.area/distance2:T(0.);
    return s.mass[c].chart.grad.project(displacement);
}

// Gradient at x of the trilinear part. The added basis xi^2 - 2*m*xi
// has zero derivative at the local centroid m.
template<class T>
__device__ void addSlope(Weights<T>& w,int target,int d,T scale,Vec<T> x) {
    int j=(d+1)%3,k=(d+2)%3;
    int bit=1<<d;
    w.w[bit][target]=w.w[bit][target]+scale;
    w.w[bit|(1<<j)][target]=w.w[bit|(1<<j)][target]+scale*x[j];
    w.w[bit|(1<<k)][target]=w.w[bit|(1<<k)][target]+scale*x[k];
    w.w[7][target]=w.w[7][target]+scale*x[j]*x[k];
}

// Weighted least squares on centroid gradient differences, in the
// current chart. For a quadratic field the fit gives its exact Hessian.
// A rank-deficient stencil instead uses the local mixed derivatives to
// leave only 2*h[d]*p_dd in each difference. Neither fit uses values.
template<class T>
__global__ void fit(Space<T> s,const int* start,const Link* links,Weights<T>* W) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=s.domain.count)return;
    auto& a=s.mass[c].chart;
    auto m=a.local(s.domain.groups[c].centre);
    int first=start[c],end=start[c+1];
    Axes<T> matrix{};
    T total=0.;
    for(int r=first+1;r<end;r++) {
        T w;
        auto h=offset(s,c,links[r],w);
        for(int d=0;d<3;d++)matrix.e[d]=matrix.e[d]+h*(w*h[d]);
        total=total+w;
    }
    auto a0=matrix.e[0],a1=matrix.e[1],a2=matrix.e[2];
    Axes<T> cofactor{{cross(a1,a2),cross(a2,a0),cross(a0,a1)}};
    T det=dot(a0,cofactor.e[0]);
    bool full=value(det)>1.e-6*value(a0.x*a1.y*a2.z);
    Weights<T> local{};
    for(int r=first+1;r<end;r++) {
        T w;
        auto h=offset(s,c,links[r],w);
        auto& other=s.mass[links[r].peer].chart;
        auto peer=other.local(s.domain.groups[links[r].peer].centre);
        Weights<T> remote{};
        for(int d=0;d<3;d++) {
            // A missing directional stencil leaves that direction Q1.
            T scale=matrix.e[d][d];
            if(!(value(scale)>1.e-6*value(total)))continue;
            T alpha=.5*w*(full ? dot(cofactor.e[d],h)/det:h[d]/scale);
            auto g=a.grad.e[d];
            auto v=g*(alpha/dot(g,g));
            addSlope(local,d,d,-alpha,full ? m:m+h);
            for(int j=0;j<3;j++)addSlope(remote,d,j,dot(v,other.grad.e[j]),peer);
        }
        W[r]=remote;
    }
    W[first]=local;
}

template<class T,class V>
__global__ void extend(Coupling<T> op,const V* p,V* q) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=op.space.domain.count)return;
    auto a=curvature(op,c,p);
    for(int i=0;i<np;i++)q[c*extended+i]=p[c*np+i];
    for(int i=0;i<3;i++)q[c*extended+np+i]=a[i];
}

// One group of eight lanes per pressure block. The coefficient index is
// contiguous in both p and the interpolation rows. A subgroup is either
// entirely active or out of range; never shuffle across a partial cell.
template<class T>
__global__ void expandBlock(Coupling<T> op,const double* p,double* q) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,c=i/np,k=i%np;
    if(c>=op.space.domain.count)return;
    Point v{};
    for(int r=op.start[c];r<op.start[c+1];r++)
        v=v+value(op.recovery[r].w[k])*p[op.link[r].peer*np+k];
    q[c*extended+k]=p[i];
    unsigned mask=0xffu<<(threadIdx.x&24);
    for(int j=np/2;j;j/=2) {
        v.x+=__shfl_down_sync(mask,v.x,j,np);
        v.y+=__shfl_down_sync(mask,v.y,j,np);
        v.z+=__shfl_down_sync(mask,v.z,j,np);
    }
    if(!k)for(int d=0;d<3;d++)q[c*extended+np+d]=v[d];
}

template<class T,class V>
__global__ void transposeExtension(Coupling<T> op,const V* q,V* p) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,c=i/np,k=i%np;
    if(c>=op.space.domain.count)return;
    V v=q[c*extended+k];
    // The constant column remains identically zero in the additional rows.
    if(k)for(int r=op.start[c];r<op.start[c+1];r++) {
        auto link=op.link[r];
        auto w=op.recovery[link.reverse].w[k];
        auto b=q+link.peer*extended+np;
        Vec<V> z{b[0],b[1],b[2]};
        if constexpr(std::is_same_v<V,double>)v=v+dot(value(w),z);
        else v=v+dot(w,z);
    }
    p[i]=v;
}
}

template<class T>
void fitPressure(Space<T> s,const int* start,const Link* links,Weights<T>* w) {
    fit<<<blocks(s.domain.count),threads>>>(s,start,links,w);
    gpu::check(cudaGetLastError(),"pressure recovery weights");
}
template<class T,class V>
void expandPressure(Coupling<T> op,const V* p,V* q) {
    if constexpr(std::is_same_v<V,double>)
        expandBlock<<<blocks(np*op.space.domain.count),threads>>>(op,p,q);
    else extend<<<blocks(op.space.domain.count),threads>>>(op,p,q);
    gpu::check(cudaGetLastError(),"expand pressure");
}
template<class T,class V>
void restrictPressure(Coupling<T> op,const V* q,V* p) {
    transposeExtension<<<blocks(op.space.domain.count*np),threads>>>(op,q,p);
    gpu::check(cudaGetLastError(),"transpose pressure recovery");
}

template void fitPressure(Space<double>,const int*,const Link*,Weights<double>*);
template void fitPressure(Space<Dual>,const int*,const Link*,Weights<Dual>*);
#define SHARP_RECOVERY(T,V) \
template void expandPressure(Coupling<T>,const V*,V*); \
template void restrictPressure(Coupling<T>,const V*,V*);
SHARP_RECOVERY(double,double)
SHARP_RECOVERY(Dual,double)
SHARP_RECOVERY(Dual,Dual)
#undef SHARP_RECOVERY
} // namespace arborflow::three::sharp
