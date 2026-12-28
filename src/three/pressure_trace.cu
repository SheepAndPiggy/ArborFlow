#include "wall_trace.cuh"
#include <algorithm>
#include <cub/block/block_reduce.cuh>

namespace arborflow::three {
namespace {
constexpr int groups=threads/8;

// Use the same fluid quadrature as the kinetic energy. This keeps the
// constant pressure mode in a low-mobility solid out of the wall datum.
template<class T>
__global__ void moments(Grid g,const Boundary<T>* band,const T* p,PressureMoment<T>* out) {
    using Reduce=cub::BlockReduce<PressureMoment<T>,threads>;
    __shared__ typename Reduce::TempStorage storage;
    PressureMoment<T> sum{};
    for(int k=blockIdx.x*threads+threadIdx.x;k<g.count*nodes;k+=gridDim.x*threads) {
        double h=g.cells[k/nodes].h;
        T w=band[k].mu0*(h*h*h*mass(k%nodes));
        sum=sum+PressureMoment<T>{w*p[k],w};
    }
    auto total=Reduce(storage).Sum(sum);
    if(threadIdx.x==0) out[blockIdx.x]=total;
}
template<class T>
__global__ void meanPressure(int count,const PressureMoment<T>* partial,T* out) {
    using Reduce=cub::BlockReduce<PressureMoment<T>,threads>;
    __shared__ typename Reduce::TempStorage storage;
    PressureMoment<T> sum{};
    for(int i=threadIdx.x;i<count;i+=threads) sum=sum+partial[i];
    auto total=Reduce(storage).Sum(sum);
    if(threadIdx.x==0) *out=value(total.volume)>0 ? total.integral/total.volume : T{};
}

template<class T>
__global__ void sites(TraceData<T> data,const PressureSite<T>* points,int count,PressureTrace<T>* out) {
    int i=blockIdx.x*groups+threadIdx.x/8;
    if(i>=count) return;
    double h=1./data.resolution;
    auto n=value(points[i].normal);
    auto x=value(points[i].point)-n*(data.sight.halfWidth-data.shift);
    bool ok=!data.status->failures && visibleSite(data.sight,x,n,
                                                 data.epsilon+data.gap*h+data.sight.halfWidth,h);
    auto v=ok ? wall_trace::trace(data,points[i]) : PressureTrace<T>{};
    if(threadIdx.x%8==0) out[i]=v;
}

template<class T>
__global__ void feet(TraceData<T> a,const Boundary<T>* band,const Vec<T>* u,
                      TraceMotion motion,PressureTrace<T>* out) {
    int i=blockIdx.x*groups+threadIdx.x/8;
    if(i>=a.grid.locations) return;
    auto g=a.grid;
    int k=g.representative(i);
    PressureTrace<T> result{};
    if(!a.status->failures && fabs(value(band[k].distance))<a.epsilon &&
       (!a.sight.counts || a.sight.counts[i]==3)) {
        auto x=g.cells[k/nodes].node(k%nodes);
        result=wall_trace::atFoot(a,band[k],{x.x,x.y,x.z},u,motion);
    }
    if(threadIdx.x%8==0) for(int j=k;j>=0;j=g.next(j)) out[j]=result;
}
}
template<class T>
void fluidPressureReference(Grid g,const Boundary<T>* band,const T* p,
                            gpu::DeviceArray<PressureMoment<T>>& partial,T* out) {
    int count=std::min(512,blocks(g.count*nodes));
    partial.resizeDiscard(count);
    moments<<<count,threads>>>(g,band,p,partial.data());
    meanPressure<<<1,threads>>>(count,partial.data(),out);
    gpu::check(cudaGetLastError(),"fluid pressure reference");
}
template<class T>
void pressureAtSites(TraceData<T> data,const PressureSite<T>* p,int n,PressureTrace<T>* out) {
    sites<<<1+(n-1)/groups,threads>>>(data,p,n,out);
    gpu::check(cudaGetLastError(),"one-sided pressure trace");
}
template<class T>
void pressureAtFeet(TraceData<T> data,const Boundary<T>* b,const Vec<T>* u,TraceMotion motion,PressureTrace<T>* out) {
    feet<<<1+(data.grid.locations-1)/groups,threads>>>(data,b,u,motion,out);
    gpu::check(cudaGetLastError(),"wall pressure reconstruction");
}
#define INSTANTIATE(T) \
template void fluidPressureReference(Grid,const Boundary<T>*,const T*,gpu::DeviceArray<PressureMoment<T>>&,T*); \
template void pressureAtSites(TraceData<T>,const PressureSite<T>*,int,PressureTrace<T>*); \
template void pressureAtFeet(TraceData<T>,const Boundary<T>*,const Vec<T>*,TraceMotion,PressureTrace<T>*);
INSTANTIATE(double)
INSTANTIATE(Dual)
#undef INSTANTIATE
} // namespace arborflow::three
