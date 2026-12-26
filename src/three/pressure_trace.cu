#include "pressure_trace.cuh"
#include "sample.cuh"
#include <algorithm>
#include <cub/block/block_reduce.cuh>

namespace diffibm::three {
namespace {
constexpr int groups=threads/8;

template<class T>
__device__ bool finite(T x) { return isfinite(value(x)) && isfinite(tangent(x)); }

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

// Cubic Hermite extension to the wall. In t=d/h, fix the linear
// coefficient at h*dp/dn. The second divided difference and the first
// forward difference then determine the quadratic and cubic terms.
template<class T>
__device__ PressureTrace<T> trace(TraceData<T> a,PressureSite<T> site) {
    if(!finite(site.normalGradient)) return {};
    auto n=site.normal;
    auto length=dot(n,n);
    if(!finite(length) || fabs(value(length)-1)>1e-8 || fabs(tangent(length))>1e-7) return {};
    for(int j=0;j<3;j++)
        if(!finite(site.point[j]) || value(site.point[j])< -1 || value(site.point[j])>2) return {};
    double h=1./a.resolution,r=a.epsilon+a.gap*h,l=r/h;
    bool valid=true;
    T p=interpolate<T,true>(a.grid,a.resolution,a.pressure,site.point+n*r,a.support,valid);
    T q=interpolate<T,true>(a.grid,a.resolution,a.pressure,site.point+n*(r+h),a.support,valid);
    T s=interpolate<T,true>(a.grid,a.resolution,a.pressure,site.point+n*(r+2*h),a.support,valid);
    if(!valid) return {};
    T slope=site.normalGradient*h;
    T second=s-q*2.+p;
    T cubic=(second*(.5*(2*l+1))-(q-p-slope))/(3*l*l+6*l+2);
    T wall=p-slope*l-second*(.5*l*l)+cubic*(l*l*(2*l+3));
    if(a.reference) wall=wall-*a.reference;
    return finite(wall) ? PressureTrace<T>{wall,site.normalGradient,1} : PressureTrace<T>{};
}

template<class T>
__global__ void sites(TraceData<T> data,const PressureSite<T>* points,int count,PressureTrace<T>* out) {
    int i=blockIdx.x*groups+threadIdx.x/8;
    if(i>=count) return;
    auto v=data.status->failures ? PressureTrace<T>{} : trace(data,points[i]);
    if(threadIdx.x%8==0) out[i]=v;
}

// Differentiate the prescribed material map twice, holding the material
// coordinates fixed. The actuator rates are constant between commands.
template<class T>
__device__ Vec<T> materialMotion(Vec<T> foot,Vec<T> n,TraceMotion motion,
                                 Vec<T>& velocity,Vec<T>& gradient) {
    const auto& f=*motion.frame;
    Tangent r=Tangent{foot.x,foot.y,foot.z}-f.center;
    if(motion.periodic) for(int j=0;j<3;j++) r[j]=r[j]-nearbyint(r[j].v);
    Tangent direction{n.x,n.y,n.z};
    auto v=f.velocity+spin(r,f)+stretch(r,f);
    auto dv=spin(direction,f)+stretch(direction,f);
    auto local=rotate(r,f.cosine,-f.sine);
    auto second=rotate({local.x,-local.y,0},f.cosine,f.sine)*f.rateDerivative;
    auto acc=Tangent{0,f.heaveAcceleration,0}+second+
             Tangent{r.x,r.y,0}*(f.rate*f.rate-f.spin*f.spin)+spin(stretch(r,f),f)*2.;
    if(motion.mode.count) {
        auto raw=motion.mode.evaluate(r.z.v);
        Dual shape{raw.x,r.z.d*raw.y};
        auto extra=bendRate(f,1.)*shape;
        auto secondBend=rotate({0,f.bendAcceleration*shape*f.axes.z/f.axes.x,0},f.cosine,f.sine);
        acc=acc+secondBend+(spin(extra,f)+stretch(extra,f))*2.;
        v=v+extra;
        dv=dv+bendRate(f,raw.y)*direction.z;
    }
    velocity=convert<T>(v);
    gradient=convert<T>(dv);
    return convert<T>(acc);
}

template<class T>
__device__ PressureTrace<T> atFoot(TraceData<T> a,const Boundary<T>& b,Point x,
                                   const Vec<T>* u,TraceMotion motion) {
    auto n=b.normal;
    auto foot=Vec<T>{x.x,x.y,x.z}-n*b.distance;
    auto gradient=b.gradient;
    auto v=b.wall-gradient*b.distance;
    auto acc=motion.custom ? Vec<T>{} : materialMotion(foot,n,motion,v,gradient);
    T normal=0;
    if(motion.initial) {
        if(!motion.uniform) return {};
        auto u0=motion.background;
        normal=dot(Vec<T>{u0.x,u0.y,u0.z}-v,n)/motion.dt;
    } else {
        if(motion.frame->controlJump || (motion.custom && !motion.stationary)) return {};
        // In a steady Eulerian extension n.AV = V.(A^T n).
        auto accel=motion.custom ? dot(v,b.strain-gradient) : dot(acc,n);
        normal=dot(convert<T>(motion.drive),n)-accel;
        if(motion.nu.v!=0 || motion.nu.d!=0) {
            // Relative normal velocity has no constant or linear term.
            // For a smooth no-slip wall and a locally affine extension
            // its second normal derivative is n dot Laplacian(u).
            double h=1./a.resolution,r=a.epsilon+a.gap*h;
            bool valid=true;
            auto p=interpolate<T,true>(a.grid,a.resolution,u,foot+n*r,a.support,valid);
            auto q=interpolate<T,true>(a.grid,a.resolution,u,foot+n*(r+h),a.support,valid);
            if(!valid) return {};
            T b0=dot(p-v-gradient*r,n)/(r*r);
            T b1=dot(q-v-gradient*(r+h),n)/((r+h)*(r+h));
            normal=normal+scalar<T>(motion.nu)*2.*(b0+(b0-b1)*(r/h));
        }
    }
    return trace(a,PressureSite<T>{foot,n,normal});
}

template<class T>
__global__ void feet(TraceData<T> a,const Boundary<T>* band,const Vec<T>* u,
                      TraceMotion motion,PressureTrace<T>* out) {
    int i=blockIdx.x*groups+threadIdx.x/8;
    if(i>=a.grid.locations) return;
    auto g=a.grid;
    int k=g.representative(i);
    PressureTrace<T> result{};
    if(!a.status->failures && fabs(value(band[k].distance))<a.epsilon)
        result=atFoot(a,band[k],g.cells[k/nodes].node(k%nodes),u,motion);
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
} // namespace diffibm::three
