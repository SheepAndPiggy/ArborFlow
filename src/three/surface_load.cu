#include "surface_load.cuh"
#include "wall_trace.cuh"
#include <algorithm>
#include <cub/block/block_reduce.cuh>

namespace arborflow::three {
namespace {
constexpr int groups=threads/8;

__device__ double length2(mesh::Vec3d a,mesh::Vec3d b) {
    Point v{a.x-b.x,a.y-b.y,a.z-b.z};
    return dot(v,v);
}

// Nelson Max's vertex weights give radial normals for a closed
// polyhedron inscribed in a sphere. These normals are used only for
// the optional curvature estimate, never for distance signs or force.
__global__ void vertexNormals(FacetMesh mesh,Tangent* out) {
    int face=blockIdx.x*blockDim.x+threadIdx.x;
    if(face>=mesh.count) return;
    auto t=mesh.triangles[face];
    unsigned index[3]={t.v0,t.v1,t.v2};
    for(int j=0;j<3;j++) {
        auto p=mesh.vertices[index[j]];
        auto u=mesh.vertices[index[(j+1)%3]]-p,v=mesh.vertices[index[(j+2)%3]]-p;
        auto weight=cross(u,v)*(1./(dot(u,u)*dot(v,v)));
        auto& dst=out[index[j]];
        for(int d=0;d<3;d++) {
            atomicAdd(&dst[d].v,weight[d].v);
            atomicAdd(&dst[d].d,weight[d].d);
        }
    }
}
__device__ Tangent normalized(Tangent a) { return a*(1./root(dot(a,a))); }

// Half the surface divergence of the linear vertex-normal interpolant.
// The two reciprocal edge vectors are the barycentric gradients.
__device__ Dual curvature(FacetMesh mesh,mesh::Triangle t,const Tangent* normals) {
    auto p=mesh.vertices[t.v0],u=mesh.vertices[t.v1]-p,v=mesh.vertices[t.v2]-p;
    auto a=normalized(normals[t.v0]),b=normalized(normals[t.v1]),c=normalized(normals[t.v2]);
    auto cp=cross(u,v);
    return (dot(b-a,cross(v,cp))+dot(c-a,cross(cp,u)))*.5/dot(cp,cp);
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

// One common pressure and traction stencil for facet quadrature and
// individual sensors. The ray starts on the material triangle, even
// when the numerical wall has been displaced by the sigma layer.
template<bool radial,class T>
__device__ PressureTrace<T> oneSide(TraceData<T> a,const Vec<T>* u,TraceMotion motion,
                                    Vec<T> x,Vec<T> n,double offset,T mean,Vec<T>& viscous) {
    double h=1./a.resolution;
    if(!visibleSite(a.sight,value(x),value(n),a.epsilon+offset+a.gap*h,h)) return {};
    Boundary<T> b{};
    b.normal=n;
    return wall_trace::atFoot<true,radial>(a,b,x+n*offset,u,motion,&viscous,mean);
}

template<class T>
__global__ void sensors(FacetMesh mesh,TraceData<T> a,const Vec<T>* u,TraceMotion motion,
                        const SurfaceSite* sites,int count,SurfaceSample<T>* out) {
    int i=blockIdx.x*groups+threadIdx.x/8;
    if(i>=count) return;
    if(!(threadIdx.x%8)) out[i]={};
    auto s=sites[i];
    if(a.status->failures || !(s.triangle>=0 && s.triangle<mesh.count && s.triangle==floor(s.triangle)
         && s.b>=0 && s.c>=0 && s.b+s.c<=1 && (s.side==1 || (mesh.membrane && s.side==-1)))) return;
    auto f=mesh.triangles[int(s.triangle)];
    auto p=convert<T>(mesh.vertices[f.v0]);
    auto e1=convert<T>(mesh.vertices[f.v1])-p,e2=convert<T>(mesh.vertices[f.v2])-p;
    auto cp=cross(e1,e2);
    if(!(value(dot(cp,cp))>0)) return;
    auto n=cp*(s.side/root(dot(cp,cp)));
    auto x=p+e1*s.b+e2*s.c;
    double offset=mesh.membrane ? membraneOffset(a.epsilon) : 0.;
    Vec<T> viscous{};
    auto y=oneSide<false>(a,u,motion,x,n,offset,T(0),viscous);
    if(!(threadIdx.x%8) && y.valid)
        out[i]={y.pressure,tangentialPart(viscous,n),n,x,a.reference ? *a.reference : T(0.),T(1.),T(!motion.initial)};
}

// Use the posed area and normal, but fix the quadrature points in
// material coordinates throughout the run, including its tangent.
template<bool radial,class T>
__global__ void integrate(FacetMesh mesh,TraceData<T> a,const Vec<T>* u,TraceMotion motion,
                          const Tangent* normals,FacetLoad<T>* out) {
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
    T mean=0;
    bool regular=true;
    if constexpr(radial) {
        __shared__ Dual H;
        if(!threadIdx.x) H=curvature(mesh,tri,normals);
        __syncthreads();
        mean=scalar<T>(H);
        double far=a.epsilon+(a.gap+2)/a.resolution;
        regular=wall_trace::finite(mean) && 1.+value(mean)*far>0;
    }
    Sum<T> acc{};
    if(!a.status->failures && value(norm)>0. && regular) {
        for(std::uint64_t i=threadIdx.x/8;i<count;i+=groups) {
            auto ab=coordinates(i,divisions);
            auto x=start+e1*ab.x+e2*ab.y;
            T pressure=0;
            Vec<T> force{};
            bool valid=true;
            for(int side=0;side<1+int(mesh.membrane);side++) {
                Vec<T> viscous{};
                auto y=oneSide<radial>(a,u,motion,x,side ? -n : n,offset,mean,viscous);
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
SurfaceView<T> SurfaceQuadrature<T>::sample(FacetMesh mesh,TraceData<T> data,const Vec<T>* velocity,
                                            TraceMotion motion,SurfaceRule rule) {
    faces_.resizeDiscard(mesh.count);
    int count=std::min(512,blocks(mesh.count));
    partial_.resizeDiscard(count);
    total_.resizeDiscard(1);
    if(rule==SurfaceRule::Stokes) {
        if(mesh.membrane || !mesh.vertexCount || motion.initial)
            throw std::invalid_argument("Stokes surface rule needs a closed surface after startup");
        normals_.resizeDiscard(mesh.vertexCount);
        normals_.fillBytes(0);
        vertexNormals<<<blocks(mesh.count),threads>>>(mesh,normals_.data());
        integrate<true><<<mesh.count,threads>>>(mesh,data,velocity,motion,normals_.data(),faces_.data());
    } else integrate<false><<<mesh.count,threads>>>(mesh,data,velocity,motion,nullptr,faces_.data());
    combine<false,T><<<count,threads>>>(mesh.count,faces_.data(),nullptr,partial_.data());
    combine<true,T><<<1,threads>>>(count,nullptr,partial_.data(),total_.data());
    gpu::check(cudaGetLastError(),"surface stress integral");
    return {mesh.count,faces_.data(),total_.data(),data.reference};
}
template<class T>
void SurfaceQuadrature<T>::observe(FacetMesh mesh,TraceData<T> a,const Vec<T>* u,TraceMotion motion,
                                    const SurfaceSite* sites,int count,SurfaceSample<T>* out) {
    sensors<<<1+(count-1)/groups,threads>>>(mesh,a,u,motion,sites,count,out);
    gpu::check(cudaGetLastError(),"single-sided material probes");
}
template class SurfaceQuadrature<double>;
template class SurfaceQuadrature<Dual>;
} // namespace arborflow::three
