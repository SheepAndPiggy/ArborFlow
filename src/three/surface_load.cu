#include "surface_load.cuh"
#include "wall_trace.cuh"
#include <algorithm>
#include <cub/block/block_reduce.cuh>

namespace diffibm::three {
namespace {
constexpr int groups=threads/8;

__device__ double length2(mesh::Vec3d a,mesh::Vec3d b) {
    Point v{a.x-b.x,a.y-b.y,a.z-b.z};
    return dot(v,v);
}

// Row j of a uniformly subdivided triangle has 2j+1 alternating
// subtriangles. Use the symmetric, degree-two rule on each one.
__device__ double2 coordinates(std::uint64_t point,int divisions) {
    auto tri=point/3;
    auto row=std::uint64_t(sqrt(double(tri)));
    int m=int(tri-row*row),i=m/2,j=int(row)-i;
    double a=1./6+(point%3==1 ? .5 : 0.);
    double b=1./6+(point%3==2 ? .5 : 0.);
    if(m%2) { a=1-a; b=-b; }
    return {(i+a)/divisions,(j+b)/divisions};
}

template<class T> struct Sum {
    T pressure;
    Vec<T> viscous,moment;
    std::uint64_t hits;
    __device__ Sum operator+(const Sum& b) const {
        return {pressure+b.pressure,viscous+b.viscous,moment+b.moment,hits+b.hits};
    }
};

// Use the posed area and normal, but fix the quadrature points in
// material coordinates throughout the run, including its tangent.
template<class T>
__global__ void integrate(FacetMesh mesh,TraceData<T> a,const Vec<T>* u,TraceMotion motion,FacetLoad<T>* out) {
    int face=blockIdx.x;
    auto tri=mesh.triangles[face];
    auto p=mesh.reference[tri.v0],q=mesh.reference[tri.v1],s=mesh.reference[tri.v2];
    double longest=sqrt(fmax(length2(p,q),fmax(length2(p,s),length2(q,s))));
    int divisions=max(1,int(ceil(a.resolution*longest)));
    std::uint64_t count=3ull*divisions*divisions;
    auto start=convert<T>(mesh.vertices[tri.v0]);
    auto e1=convert<T>(mesh.vertices[tri.v1])-start;
    auto e2=convert<T>(mesh.vertices[tri.v2])-start;
    auto cp=cross(e1,e2);
    auto norm=root(dot(cp,cp));
    auto n=value(norm)>0 ? cp*(1/norm) : Vec<T>{};
    auto pivot=convert<T>(motion.frame->center);
    double offset=mesh.membrane ? membraneOffset(a.epsilon) : 0.;
    Sum<T> acc{};
    if(!a.status->failures && value(norm)>0.) {
        for(std::uint64_t i=threadIdx.x/8;i<count;i+=groups) {
            auto ab=coordinates(i,divisions);
            auto x=start+e1*ab.x+e2*ab.y;
            T pressure=0;
            Vec<T> force{};
            bool valid=true;
            for(int side=0;side<1+int(mesh.membrane);side++) {
                Boundary<T> b{};
                b.normal=side ? -n : n;
                Vec<T> viscous{};
                auto site=x+b.normal*offset;
                auto y=wall_trace::atFoot<true>(a,b,site,u,motion,&viscous);
                valid=valid && y.valid;
                pressure=pressure+(side ? -y.pressure : y.pressure);
                force=force+viscous;
            }
            if(valid && !(threadIdx.x%8))
                acc=acc+Sum<T>{pressure,force,cross(x-pivot,force-n*pressure),1};
        }
    }
    __shared__ Sum<T> rows[groups];
    if(!(threadIdx.x%8)) rows[threadIdx.x/8]=acc;
    __syncthreads();
    if(threadIdx.x) return;
    for(int i=1;i<groups;i++) acc=acc+rows[i];
    FacetLoad<T> result{};
    result.normal=n;
    result.area=norm*.5;
    result.coverage=double(acc.hits)/count;
    if(acc.hits==count) {
        result.pressure=acc.pressure/double(count);
        result.viscous=acc.viscous*(1./count);
        result.moment=acc.moment*(result.area/double(count));
    }
    out[face]=result;
}
} // namespace

template<class T>
__device__ SurfaceLoad<T> operator+(const SurfaceLoad<T>& a,const SurfaceLoad<T>& b) {
    return {a.pressureForce+b.pressureForce,a.viscousForce+b.viscousForce,
            a.moment+b.moment,a.area+b.area,a.coverage+b.coverage,a.valid*b.valid};
}

namespace {
template<bool finish,class T>
__global__ void combine(int count,const FacetLoad<T>* face,const SurfaceLoad<T>* partial,SurfaceLoad<T>* out) {
    using Reduce=cub::BlockReduce<SurfaceLoad<T>,threads>;
    __shared__ typename Reduce::TempStorage storage;
    SurfaceLoad<T> sum{};
    sum.valid=1;
    for(int i=blockIdx.x*threads+threadIdx.x;i<count;i+=gridDim.x*threads) {
        if constexpr(finish) sum=sum+partial[i];
        else {
            auto f=face[i];
            sum=sum+SurfaceLoad<T>{f.normal*(-f.area*f.pressure),f.viscous*f.area,f.moment,f.area,
                                   f.coverage*value(f.area),double(f.coverage==1.)};
        }
    }
    auto total=Reduce(storage).Sum(sum);
    if(threadIdx.x) return;
    if constexpr(finish) {
        if(!total.valid) total.pressureForce=total.viscousForce=total.moment={};
        double area=value(total.area);
        total.coverage=area>0 ? total.coverage/area : 0.;
    }
    out[blockIdx.x]=total;
}
}

template<class T>
SurfaceView<T> SurfaceQuadrature<T>::sample(FacetMesh mesh,TraceData<T> data,const Vec<T>* velocity,TraceMotion motion) {
    faces_.resizeDiscard(mesh.count);
    int count=std::min(512,blocks(mesh.count));
    partial_.resizeDiscard(count);
    total_.resizeDiscard(1);
    integrate<<<mesh.count,threads>>>(mesh,data,velocity,motion,faces_.data());
    combine<false,T><<<count,threads>>>(mesh.count,faces_.data(),nullptr,partial_.data());
    combine<true,T><<<1,threads>>>(count,nullptr,partial_.data(),total_.data());
    gpu::check(cudaGetLastError(),"surface stress integral");
    return {mesh.count,faces_.data(),total_.data(),data.reference};
}
template class SurfaceQuadrature<double>;
template class SurfaceQuadrature<Dual>;
} // namespace diffibm::three
