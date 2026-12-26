#include "surface.cuh"
#include "kinematics.cuh"
#include <Refit.cuh>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <cmath>

namespace diffibm::three {
namespace {
using Code=std::uint64_t;
octree::MotionGrid3D settings(const Options& o) {
    double h=std::nextafter(1./o.grid.roots,0.);
    double e=o.epsilonCells/(o.grid.roots<<(o.grid.level-1));
    return {{{0,0,0},{1,1,1}},{h,h,h},{0,0,0},octree::Level(o.grid.level),
            {{e,e,e},{1-e,1-e,1-e}},o.grid.layers};
}
__device__ Point coordinates(mesh::Vec3d v) { return {v.x,v.y,v.z}; }
__device__ Point normalized(Point v) { return v*(1./sqrt(dot(v,v))); }
__device__ void store(double* p,Point x) { p[0]=x.x; p[1]=x.y; p[2]=x.z; }
__device__ Point load(const double* p) { return {p[0],p[1],p[2]}; }
__device__ int index(mesh::Triangle t,int k) {
    return k==0 ? t.v0 : k==1 ? t.v1 : t.v2;
}
// SurfaceData feature ordering: AB, AC, BC. Follow the oriented boundary
// AB, CA, BC so a matched edge must have the opposite orientation.
__device__ int start(int e) { return e==0 ? 0 : e==1 ? 2 : 1; }

__global__ void edges(surface::LbvhView view,const mesh::Triangle* topology,
                      const unsigned* ids,int* parent,Code* keys,int* order,Point pivot,double* moments) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=view.triangleCount) return;
    if(i<view.triangleCount-1) {
        parent[view.left[i]]=i;
        parent[view.right[i]]=i;
    }
    auto t=topology[ids[i]];
    for(int e=0;e<3;e++) {
        int j=start(e);
        unsigned a=index(t,j), b=index(t,(j+1)%3);
        keys[3*i+e]=(Code(min(a,b))<<32)|max(a,b);
        order[3*i+e]=3*i+e;
    }
    auto& v=view.triangles[i];
    auto a=load(v.v[0])-pivot,b=load(v.v[1])-pivot,c=load(v.v[2])-pivot;
    double volume=dot(a,cross(b,c))/6;
    auto first=(a+b+c)*(0.25*volume);
    atomicAdd(moments,volume);
    for(int d=0;d<3;d++) atomicAdd(moments+1+d,first[d]);
}
__global__ void pairs(int n,const Code* keys,const int* order,const mesh::Triangle* topology,
                      const unsigned* ids,int* neighbor,int* invalid) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*2;
    if(i>=n) return;
    if(i+1>=n || keys[i]!=keys[i+1] || (i && keys[i]==keys[i-1])) {
        atomicExch(invalid,1);
        return;
    }
    int a=order[i], b=order[i+1];
    if(index(topology[ids[a/3]],start(a%3))==index(topology[ids[b/3]],start(b%3)))
        atomicExch(invalid,1);
    neighbor[a]=b/3;
    neighbor[b]=a/3;
}
__global__ void moveVertices(int n,const mesh::Vec3d* initial,Point pivot,const Frame* state,
                             mesh::Vec3d* positions,Tangent* dual,double margin,unsigned* invalid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto r=coordinates(initial[i])-pivot;
    auto scale=state->axes.x/state->axes.z;
    auto p=state->center+rotate({scale*r.x,r.y/scale,r.z},state->cosine,state->sine);
    if(invalid) for(int a=0;a<3;a++)
        if(!(p[a].v>=margin && p[a].v<=1-margin)) atomicExch(invalid,1u);
    positions[i]={p.x.v,p.y.v,p.z.v};
    dual[i]=p;
}
__global__ void faceNormals(int n,const mesh::Triangle* topology,const unsigned* ids,
                            const mesh::Vec3d* pos,surface::TriangleD* tri,
                            surface::NormalD* normals,Point* vertices) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto t=topology[ids[i]];
    Point p[3];
    for(int j=0;j<3;j++) {
        p[j]=coordinates(pos[index(t,j)]);
        store(tri[i].v[j],p[j]);
    }
    auto normal=normalized(cross(p[1]-p[0],p[2]-p[0]));
    store(normals[i].v,normal);
    for(int j=0;j<3;j++) {
        auto u=p[(j+1)%3]-p[j],v=p[(j+2)%3]-p[j];
        auto w=cross(u,v);
        double angle=atan2(sqrt(dot(w,w)),dot(u,v));
        auto& vertex=vertices[index(t,j)];
        for(int d=0;d<3;d++) atomicAdd(&vertex[d],angle*normal[d]);
    }
}
__global__ void pseudonormals(int n,const mesh::Triangle* topology,const unsigned* ids,
                              const int* neighbor,const Point* vertices,const surface::NormalD* normals,
                              surface::PseudoNormalsD* pseudo) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    for(int e=0;e<3;e++) {
        store(pseudo[i].n[e],normalized(vertices[index(topology[ids[i]],e)]));
        auto edge=load(normals[i].v)+load(normals[neighbor[3*i+e]].v);
        store(pseudo[i].n[3+e],normalized(edge));
    }
}

// Differentiate the active nearest feature. A change of nearest feature,
// edge ties and the medial axis are nonsmooth geometric events.
__device__ Dual distanceNormal(surface::LbvhView view,const mesh::Triangle* topology,
                               const unsigned* ids,const Tangent* p,const double* point,
                               const surface::NearestResult& nearest,Tangent& n) {
    int i=nearest.triangle;
    auto t=topology[ids[i]];
    double q[3];
    int feature=surface::closestPointOnTriangle(view.triangles[i],point,q);
    Tangent x{point[0],point[1],point[2]};
    if(feature==surface::FeatureFace) {
        auto u=p[t.v1]-p[t.v0],v=p[t.v2]-p[t.v0];
        auto a=cross(u,v);
        n=a*(1/root(dot(a,a)));
        return dot(n,x-p[t.v0]);
    }
    Tangent closest;
    if(feature<=surface::FeatureVertexC) {
        closest=p[index(t,feature)];
    } else {
        int j=start(feature-3);
        auto a=p[index(t,j)],v=p[index(t,(j+1)%3)]-a;
        closest=a+v*(dot(x-a,v)/dot(v,v));
    }
    auto dx=x-closest;
    if(nearest.distance<1e-13) {
        auto a=load(view.pseudoNormals[i].n[feature]);
        n={a.x,a.y,a.z};
        return dot(dx,n);
    }
    Dual d=nearest.sign*root(dot(dx,dx));
    n=dx*(1/d);
    return d;
}
template<class T>
__global__ void query(Grid g,surface::LbvhView view,const mesh::Triangle* topology,
                      const unsigned* ids,const Tangent* vertices,const Frame* state,double eps,
                      Boundary<T>* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.locations) return;
    int k=g.representative(i);
    auto x=g.cells[k/27].node(k%27);
    double p[3]={x.x,x.y,x.z};
    Boundary<T> b{};
    if(surface::boxDistanceSq(view.boxes[0],p)>4*eps*eps) {
        b.distance=2*eps;
        b.mu0=1;
        for(int j=k;j>=0;j=g.next(j)) out[j]=b;
        return;
    }
    auto near=surface::nearestSurfacePoint(view,p);
    Tangent r=Tangent{x.x,x.y,x.z}-state->center;
    b.wall=convert<T>(state->velocity+spin(r,*state)+stretch(r,*state));
    if(near.distance>=2*eps) {
        b=moments(b,T(near.sign*near.distance),eps);
        for(int j=k;j>=0;j=g.next(j)) out[j]=b;
        return;
    }
    Tangent n;
    auto d=distanceNormal(view,topology,ids,vertices,p,near,n);
    b.normal=convert<T>(n);
    auto strain=stretch(n,*state);
    b.gradient=convert<T>(strain+spin(n,*state));
    b.strain=convert<T>(strain*2.);
    b=moments(b,scalar<T>(d),eps);
    for(int j=k;j>=0;j=g.next(j)) out[j]=b;
}
}

MovingSurface::MovingSurface(const Options& o,const mesh::Geometry& wall)
    : pivot_(o.body.origin),margin_(settings(o).envelope.min.x),generator_(settings(o),wall) {
    if(wall.triangles.size()<4 || wall.triangles.size()>size_t(INT_MAX)/3)
        throw std::invalid_argument("invalid triangle count");
    reference_.build(wall,{},false);
    topology_.upload(wall.triangles);
    initial_.upload(wall.positions);
    posed_.resizeDiscard(initial_.size());
    differentiated_.resizeDiscard(initial_.size());
    int n=reference_.triangleCount();
    triangles_.resizeDiscard(n);
    normals_.resizeDiscard(n);
    pseudo_.resizeDiscard(n);
    vertexNormal_.resizeDiscard(initial_.size());
    boxes_.resizeDiscard(2*n-1);
    parents_.resizeDiscard(2*n-1);
    parents_.fillBytes(0xff);
    arrivals_.resizeDiscard(n-1);
    neighbor_.resizeDiscard(3*n);
    gpu::DeviceArray<Code> keys(3*n);
    gpu::DeviceArray<int> order(3*n),invalid(1);
    invalid.fillBytes(0);
    moments_.fillBytes(0);
    auto ids=reference_.sortedTriangleIds().data();
    edges<<<blocks(n),threads>>>(reference_.view(),topology_.data(),ids,parents_.data(),
                                 keys.data(),order.data(),pivot_,moments_.data());
    gpu::check(cudaGetLastError(),"index mesh adjacency");
    thrust::sort_by_key(thrust::device,keys.data(),keys.data()+3*n,order.data());
    pairs<<<blocks((3*n+1)/2),threads>>>(3*n,keys.data(),order.data(),topology_.data(),
                                         ids,neighbor_.data(),invalid.data());
    gpu::check(cudaGetLastError(),"pair surface edges");
    if(invalid.download()[0] || !(moments_.download()[0]>0))
        throw std::invalid_argument("expected a closed, consistently outward-oriented surface");
}
surface::LbvhView MovingSurface::bvh() const {
    auto view=reference_.view();
    view.triangles=triangles_.data();
    view.boxes=boxes_.data();
    view.normals=normals_.data();
    view.pseudoNormals=pseudo_.data();
    return view;
}
void MovingSurface::pose(const Frame* frame,bool adapt) {
    if(!adapt) invalid_.fillBytes(0);
    moveVertices<<<blocks(posed_.size()),threads>>>(posed_.size(),initial_.data(),pivot_,frame,
                                                    posed_.data(),differentiated_.data(),margin_,
                                                    adapt ? nullptr : invalid_.data());
    gpu::check(cudaGetLastError(),"deform surface vertices");
    if(adapt) {
        const octree::VertexFrame3D input{{posed_.data(),posed_.size()},{},octree::VertexMemory::Device};
        generator_.updateVertices({&input,1});
    } else if(invalid_.download()[0]) {
        throw std::invalid_argument("moving surface left the wall envelope");
    }
    int n=triangles_.size();
    auto ids=reference_.sortedTriangleIds().data();
    vertexNormal_.fillBytes(0);
    faceNormals<<<blocks(n),threads>>>(n,topology_.data(),ids,posed_.data(),triangles_.data(),
                                       normals_.data(),vertexNormal_.data());
    pseudonormals<<<blocks(n),threads>>>(n,topology_.data(),ids,neighbor_.data(),vertexNormal_.data(),
                                         normals_.data(),pseudo_.data());
    gpu::check(cudaGetLastError(),"update surface normals");
    surface::refitTriangles(bvh(),parents_.data(),arrivals_.data(),boxes_.data());
}
template<class T>
void MovingSurface::measure(Grid g,const Frame* frame,double eps,Boundary<T>* band) const {
    query<<<blocks(g.locations),threads>>>(g,bvh(),topology_.data(),reference_.sortedTriangleIds().data(),
                                             differentiated_.data(),frame,eps,band);
    gpu::check(cudaGetLastError(),"query moving surface");
}
template void MovingSurface::measure(Grid,const Frame*,double,Boundary<double>*) const;
template void MovingSurface::measure(Grid,const Frame*,double,Boundary<Dual>*) const;
} // namespace diffibm::three
