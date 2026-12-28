#include "surface.cuh"
#include "solid_projection.cuh"
#include "kinematics.cuh"
#if __has_include(<SurfaceProximity3D.cuh>)
#include <SurfaceProximity3D.cuh>
#endif
#if !__has_include(<ArborMesh3D.hpp>)
#include <Refit.cuh>
#endif
#include <thrust/equal.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <cmath>
#include <cfloat>

namespace arborflow::three {
namespace {
using Code=std::uint64_t;
octree::MotionGrid3D settings(const Options& o) {
    double h=std::nextafter(1./o.grid.roots,0.);
    double e=o.kernelCells()/(o.grid.roots<<(o.grid.level-1));
    if(o.membrane) e+=membraneOffset(e);
    octree::MotionGrid3D cfg{{{0,0,0},{1,1,1}},{h,h,h},{0,0,0},octree::Level(o.grid.level),
                             {{e,e,e},{1-e,1-e,1-e}},o.grid.layers};
#if __has_include(<ArborMesh3D.hpp>)
    // ArborFlow uses the full IBM partition and recomputes its own signed
    // distance. No seed or connected component labels are needed.
    cfg.classifyZones=false;
#endif
    return cfg;
}
__device__ Point coordinates(mesh::Vec3d v) { return {v.x,v.y,v.z}; }
using surface_detail::index;
using surface_detail::start;
using surface_detail::normalized;
using surface_detail::load;
using surface_detail::distanceNormal;
__device__ void store(double* p,Point x) { p[0]=x.x; p[1]=x.y; p[2]=x.z; }

// Apply the design in the material frame only once. In particular,
// the direction changes position but is not an extra wall velocity.
__global__ void designReference(int n,mesh::Vec3d* x,const Point* delta,const Point* seed,
                                Point* direction,bool fixedSections,int* invalid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Point a=delta ? delta[i] : Point{},b=seed ? seed[i] : Point{};
    auto p=coordinates(x[i])+a;
    if(!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z) ||
       !isfinite(b.x) || !isfinite(b.y) || !isfinite(b.z) ||
       (fixedSections && (a.z!=0 || b.z!=0)))atomicExch(invalid,1);
    x[i]={p.x,p.y,p.z};
    if(direction)direction[i]=b;
}
__device__ Tangent relative(const mesh::Vec3d* x,const Point* direction,unsigned i,Point pivot) {
    auto p=coordinates(x[i])-pivot;
    auto d=direction ? direction[i] : Point{};
    return {{p.x,d.x},{p.y,d.y},{p.z,d.z}};
}
__device__ void accumulate(Dual* dst,Dual v) {
    atomicAdd(&dst->v,v.v);
    if(v.d!=0.)atomicAdd(&dst->d,v.d);
}

__global__ void getSections(int n,const mesh::Vec3d* p,double pivot,double* z) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) z[i]=p[i].z-pivot;
}
__global__ void checkSections(SpanMode mode,int* invalid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=mode.count) return;
    if(!isfinite(mode.amp[i]) || (i && mode.z[i]==mode.z[i-1] && mode.amp[i]!=mode.amp[i-1]))
        atomicExch(invalid,1);
}

__global__ void edges(surface::LbvhView view,const mesh::Triangle* topology,
                      const unsigned* ids,int* parent,Code* keys,int* order,Point pivot,Dual* moments,
                      SpanMode mode,int* invalid,const mesh::Vec3d* x,const Point* direction,
                      surface::TriangleD* sheet) {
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
    if(sheet) for(int j=0;j<3;j++) store(sheet[i].v[j],coordinates(x[index(t,j)]));
    auto a=relative(x,direction,t.v0,pivot),b=relative(x,direction,t.v1,pivot),c=relative(x,direction,t.v2,pivot);
    auto face=cross(b-a,c-a);
    double area2=dot(face,face).v;
    if(!(area2>0 && isfinite(area2))) atomicExch(invalid,1);
    Dual volume=dot(a,cross(b,c))/6;
    auto first=(a+b+c)*(0.25*volume);
    accumulate(moments,volume);
    for(int d=0;d<3;d++) accumulate(moments+1+d,first[d]);
    if(mode.count) {
        int i0=mode.section(a.z.v),i1=mode.section(b.z.v),i2=mode.section(c.z.v);
        if(max(i0,max(i1,i2))-min(i0,min(i1,i2))>1) atomicExch(invalid,1);
        // Integral of phi(z) over the body via div(0,y phi,0).
        // The product of two affine functions is quadratic on each face.
        double u=mode.amp[i0],w=mode.amp[i1],q=mode.amp[i2];
        Dual sum=(a.y+b.y+c.y)*(u+w+q)+a.y*u+b.y*w+c.y*q;
        accumulate(moments+4,face.y*sum/24);
    }
}
__global__ void pairs(int n,const Code* keys,const int* order,const mesh::Triangle* topology,
                      const unsigned* ids,int* neighbor,bool membrane,int* invalid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    bool left=i>0 && keys[i-1]==keys[i];
    bool right=i+1<n && keys[i+1]==keys[i];
    int a=order[i];
    if(left==right) {
        // An open edge uses its own face normal. Three or more faces
        // incident on an edge are ambiguous for either representation.
        if(left || !membrane) atomicExch(invalid,1);
        neighbor[a]=a/3;
        return;
    }
    int b=order[left ? i-1 : i+1];
    auto ta=topology[ids[a/3]],tb=topology[ids[b/3]];
    int ia=start(a%3),ib=start(b%3);
    // Reversed duplicates would cancel the pseudonormal at every corner.
    if(index(ta,ia)==index(tb,ib) || index(ta,(ia+2)%3)==index(tb,(ib+2)%3))
        atomicExch(invalid,1);
    neighbor[a]=b/3;
}
__global__ void moveVertices(int n,const mesh::Vec3d* initial,const Point* direction,Point pivot,const Frame* state,
                             SpanMode mode,mesh::Vec3d* positions,Tangent* dual,double margin,
                             int roots,double reach,unsigned* invalid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto r=relative(initial,direction,i,pivot);
    auto scale=state->axes.x/state->axes.z;
    Dual y=r.y;
    if(mode.count) y=y+state->bend*mode.evaluate(r.z.v).x;
    auto p=state->center+rotate({scale*r.x,y/scale,r.z},state->cosine,state->sine);
    if(invalid) {
        auto shift=roots ? RootShift::centered(*state,roots) : RootShift{};
        for(int a=0;a<3;a++) {
            double x=p[a].v;
            if(roots) {
                // Within the active band, the image nearest the pivot
                // must be the unique relevant image of this surface.
                if(!(fabs(x-state->center[a].v)+reach<.5)) atomicExch(invalid,1u);
                x-=double(shift.offset[a])/roots;
            }
            if(!(x>=margin && x<=1-margin)) atomicExch(invalid,1u);
        }
    }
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

// Only in the solid, two nearby surface sheets may compete for the
// nearest point. Keep the exact signed distance for the BDIM moments.
// Blend compatible, face-interior projections with inverse-distance
// weights. A common scale cancels from both the normal and its tangent.
__device__ Tangent solidNormal(surface::LbvhView view,const mesh::Triangle* topology,
                               const unsigned* ids,const Tangent* vertices,const double* p,
                               const surface::NearestResult& near,const int* parents,Dual distance,Tangent n) {
    constexpr double cutoff=1.04; // cutoff^-1024 < 4e-18
    double radius2=near.distance*near.distance*cutoff*cutoff;
    int first=view.triangleCount-1;
    Tangent sum=n;
    bool mixed=false;
    for(int i=0;;) {
        if(surface::boxDistanceSq(view.boxes[i],p)<=radius2) {
            if(i<first) { i=view.left[i]; continue; }
            int t=i-first;
            double q[3];
            if(t!=near.triangle &&
               surface::closestPointOnTriangle(view.triangles[t],p,q)==surface::FeatureFace) {
                Point diff{q[0]-p[0],q[1]-p[1],q[2]-p[2]};
                if(dot(diff,diff)<=radius2 && dot(load(view.normals[t].v),value(n))>.5) {
                    auto face=topology[ids[t]];
                    auto u=vertices[face.v1]-vertices[face.v0],v=vertices[face.v2]-vertices[face.v0];
                    auto m=cross(u,v);
                    m=m*(1/root(dot(m,m)));
                    auto other=dot(m,vertices[face.v0]-Tangent{p[0],p[1],p[2]});
                    if(other.v>0) {
                        auto x=-distance/other;
                        for(int k=0;k<10;k++) x=x*x;
                        sum=sum+m*x;
                        mixed=true;
                    }
                }
            }
        }
        // Traverse the generator's existing LBVH without another stack.
        while(i && i==view.right[parents[i]]) i=parents[i];
        if(!i) break;
        i=view.right[parents[i]];
    }
    return mixed ? sum*(1/root(dot(sum,sum))) : n;
}
// A previous triangle is just an initial distance bound. The same
// slot may refer to a different physical point after AMR. Search the
// current BVH regardless, including all closer competitors.
__device__ surface::NearestResult findSurface(surface::LbvhView view,const unsigned* ids,
                                               const double p[3],double active,int hint) {
#if __has_include(<SurfaceProximity3D.cuh>)
    surface::QueryOptions3D options;
    options.tieDistance=64*DBL_EPSILON; // unit periodic coordinates
    auto hit=surface::closestSurface({view,ids},p,options,hint);
    // The fast API breaks ties by input ID. Preserve the original wall
    // selection on a medial plane and at contact, where two nominally
    // equivalent distances can give opposite normals.
    // On the continuation of an open sheet, zero sign can also mean
    // a nonzero tangential edge distance. It must never zero that length.
    if(hit.triangle>=0 && hit.sign && (hit.distance>=active ||
                                      (hit.distance>options.tieDistance && hit.alternative<0)))
        return {hit.distance,{hit.point.x,hit.point.y,hit.point.z},hit.sign,hit.triangle};
#endif
    return surface::nearestSurfacePoint(view,p);
}
template<bool regularized,class T>
__global__ void query(Grid g,surface::LbvhView view,const mesh::Triangle* topology,
                      const unsigned* ids,const Tangent* vertices,const Frame* state,double eps,
                      SpanMode mode,const int* adjacent,const int* parents,bool membrane,
                      bool periodic,int* hints,int previous,Boundary<T>* out,const surface::TriangleD* sheet) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.locations) return;
    int k=g.representative(i);
    auto x=g.cells[k/27].node(k%27);
    if(periodic) for(int a=0;a<3;a++) x[a]-=nearbyint(x[a]-state->center[a].v);
    double p[3]={x.x,x.y,x.z};
    Boundary<T> b{};
    double active=membrane ? sheetReach(2*eps+membraneOffset(eps),mode.count!=0) : 2*eps;
    if(surface::boxDistanceSq(view.boxes[0],p)>active*active) {
        if(hints) hints[i]=-1;
        b.distance=2*eps;
        b.mu0=1;
        for(int j=k;j>=0;j=g.next(j)) out[j]=b;
        return;
    }
    auto near=findSurface(view,ids,p,active,i<previous ? hints[i] : -1);
    if(hints) hints[i]=near.triangle;
    Tangent r=Tangent{x.x,x.y,x.z}-state->center;
    auto speed=state->velocity+spin(r,*state)+stretch(r,*state);
    double2 bend{};
    if(mode.count) {
        bend=mode.evaluate(r.z.v);
        speed=speed+bendRate(*state,bend.x);
    }
    b.wall=convert<T>(speed);
    if(near.distance>=active) {
        b=moments(b,T(membrane ? 2*eps : near.sign*near.distance),eps);
        for(int j=k;j>=0;j=g.next(j)) out[j]=b;
        return;
    }
    Tangent n;
    const int* contactFaces=nullptr;
    if constexpr(std::is_same_v<T,Dual>) contactFaces=adjacent;
    Dual d=distanceNormal(view,topology,ids,vertices,p,near,n,contactFaces);
    Dual confidence=1.,effective=d;
    if(regularized && fabs(d.v)>1.e-10) {
        auto branch=surface_detail::solidProjection(view,topology,ids,vertices,p,parents,d,n,near.distance);
        n=branch.normal;
        effective=branch.depth;
        confidence=branch.confidence;
    } else if(!membrane && d.v< -1e-10)
        n=solidNormal(view,topology,ids,vertices,p,near,parents,d,n);
    else if(mode.count && near.distance>1e-12) {
        surface_detail::BendProjection projection{view,topology,ids,vertices,adjacent,sheet};
        projection.apply(p,near,state->center.z.v+mode.z[0],state->center.z.v+mode.z[mode.count-1],d,n);
    }
    b.normal=convert<T>(n);
    auto strain=stretch(n,*state);
    auto gradient=strain+spin(n,*state);
    strain=strain*2.;
    if(mode.count) {
        auto dz=bendRate(*state,bend.y);
        gradient=gradient+dz*n.z;
        strain=strain+dz*n.z;
        strain.z=strain.z+dot(dz,n);
    }
    b.gradient=convert<T>(gradient);
    b.strain=convert<T>(strain);
    b=membrane ? membraneMoments(b,scalar<T>(d),eps) : moments(b,scalar<T>(d),eps);
    if(regularized && confidence.v<1.) {
        auto adjusted=moments(b,scalar<T>(effective),eps);
        b.mu0=adjusted.mu0;
        b.mu1=adjusted.mu1*scalar<T>(confidence);
        b.extension=b.extension*scalar<T>(confidence);
    }
    for(int j=k;j>=0;j=g.next(j)) out[j]=b;
}
}

MovingSurface::MovingSurface(const Options& o,const mesh::Geometry& wall,
                             std::span<const double> spanMode,SurfaceDesign design)
    : pivot_(o.body.origin),margin_(settings(o).envelope.min.x),membrane_(o.membrane),smoothSolid_(o.smoothSolid) {
    if((!membrane_ && wall.triangles.size()<4) || wall.triangles.size()>size_t(INT_MAX)/3)
        throw std::invalid_argument("invalid triangle count");
    if(o.periodicSurface) {
        double h=1./(o.grid.roots<<(o.grid.level-1));
        periodicRoots_=o.grid.roots;
        reach_=sheetReach(margin_+o.kernelCells()*h,membrane_ && !spanMode.empty());
        margin_=std::max(margin_,(double(o.grid.layers)+1)*h);
    } else generator_.emplace(settings(o),wall);
    reference_.build(wall,{},false);
    topology_.upload(wall.triangles);
    initial_.upload(wall.positions);
    posed_.resizeDiscard(initial_.size());
    differentiated_.resizeDiscard(initial_.size());
    int n=reference_.triangleCount();
    parents_.resizeDiscard(2*n-1);
    parents_.fillBytes(0xff);
    neighbor_.resizeDiscard(3*n);
    gpu::DeviceArray<Code> keys(3*n);
    gpu::DeviceArray<int> order(3*n),invalid(1);
    invalid.fillBytes(0);
    moments_.fillBytes(0);
    if(!design.displacement.empty() || !design.direction.empty()) {
        int device;
        gpu::check(cudaGetDevice(&device),"active shape device");
        for(auto field:{design.displacement,design.direction}) {
            if(field.empty())continue;
            if(field.size()!=initial_.size() || field.size()>INT_MAX)
                throw std::invalid_argument("expected one design vector per input vertex");
            cudaPointerAttributes attr{};
            gpu::check(cudaPointerGetAttributes(&attr,field.data()),"check design array");
            if(attr.type!=cudaMemoryTypeDevice || attr.device!=device)
                throw std::invalid_argument("design vectors must be on the current CUDA device");
        }
        direction_.resizeDiscard(design.direction.size());
        designReference<<<blocks(initial_.size()),threads>>>(initial_.size(),initial_.data(),
            design.displacement.empty()?nullptr:design.displacement.data(),
            design.direction.empty()?nullptr:design.direction.data(),direction_.data(),!spanMode.empty(),invalid.data());
        gpu::check(cudaGetLastError(),"reference vertex offsets");
        if(invalid.download()[0])
            throw std::invalid_argument("nonfinite design or a displaced bending station");
        if(!design.displacement.empty() && membrane_ && !spanMode.empty())
            referenceSheet_.resizeDiscard(n);
    }
    if(!spanMode.empty()) {
        if(spanMode.size()!=initial_.size() || spanMode.size()>INT_MAX)
            throw std::invalid_argument("expected one displacement per reference vertex");
        sectionZ_.resizeDiscard(initial_.size());
        shape_.upload(spanMode.data(),spanMode.size());
        getSections<<<blocks(initial_.size()),threads>>>(initial_.size(),initial_.data(),pivot_.z,sectionZ_.data());
        auto z=sectionZ_.data(),y=shape_.data();
        thrust::sort_by_key(thrust::device,z,z+initial_.size(),y);
        checkSections<<<blocks(initial_.size()),threads>>>(mode(),invalid.data());
        auto end=thrust::unique_by_key(thrust::device,z,z+initial_.size(),y);
        sectionZ_.resizeDiscard(end.first-z);
        shape_.resizeDiscard(sectionZ_.size());
    }
    auto ids=reference_.sortedTriangleIds().data();
    edges<<<blocks(n),threads>>>(reference_.view(),topology_.data(),ids,parents_.data(),
                                 keys.data(),order.data(),pivot_,moments_.data(),mode(),invalid.data(),
                                 initial_.data(),direction_.data(),referenceSheet_.data());
    gpu::check(cudaGetLastError(),"index mesh adjacency");
    if(!spanMode.empty() && invalid.download()[0])
        throw std::invalid_argument("bending needs one finite y displacement per z and adjacent sections");
    thrust::sort_by_key(thrust::device,keys.data(),keys.data()+3*n,order.data());
    pairs<<<blocks(3*n),threads>>>(3*n,keys.data(),order.data(),topology_.data(),
                                         ids,neighbor_.data(),membrane_,invalid.data());
    gpu::check(cudaGetLastError(),"pair surface edges");
    if(invalid.download()[0] || (!membrane_ && !(moments_.download()[0].v>0)))
        throw std::invalid_argument(membrane_ ? "expected a consistently oriented manifold sheet"
                                               : "expected a closed, consistently outward-oriented surface");
}
surface::LbvhView MovingSurface::bvh() const {
    if(borrowed_.triangleCount) return borrowed_;
    auto view=reference_.view();
    view.triangles=triangles_.data();
    view.boxes=boxes_.data();
    view.normals=normals_.data();
    view.pseudoNormals=pseudo_.data();
    return view;
}
void MovingSurface::pose(const Frame* frame,bool adapt) {
    if(adapt && periodicRoots_) throw std::logic_error("periodic layout needs the centered forest");
    borrowed_={};
    borrowedParents_=nullptr;
    bool validate=!adapt;
#if __has_include(<SurfaceNormals3D.hpp>)
    // poseVertices checks the moving envelope even on steps without AMR.
    if(generator_) validate=false;
#endif
    if(validate) invalid_.fillBytes(0);
    moveVertices<<<blocks(posed_.size()),threads>>>(posed_.size(),initial_.data(),direction_.data(),pivot_,frame,
                                                    mode(),posed_.data(),differentiated_.data(),margin_,
                                                    periodicRoots_,reach_,validate ? invalid_.data() : nullptr);
    gpu::check(cudaGetLastError(),"deform surface vertices");
    const octree::VertexFrame3D input{{posed_.data(),posed_.size()},{},octree::VertexMemory::Device};
    if(adapt) generator_.value().updateVertices({&input,1});
    if(validate && invalid_.download()[0]) {
        if(periodicRoots_) throw std::invalid_argument("surface and its kernel or refinement layers exceed the periodic window");
        throw std::invalid_argument("moving surface left the wall envelope");
    }
    int n=reference_.triangleCount();
    auto ids=reference_.sortedTriangleIds().data();
#if __has_include(<SurfaceNormals3D.hpp>)
    if(generator_) {
        auto view=adapt ? generator_->surfaceView(true) : generator_->poseVertices({&input,1},true);
        if(!checkedOrder_) {
            // The connectivity and sorted-to-input permutations of both
            // trees are fixed. The crease walk uses our own sorted IDs.
            sharedOrder_=view.bvh.triangleCount==n && view.inputIds &&
                         thrust::equal(thrust::device,ids,ids+n,view.inputIds);
            checkedOrder_=true;
        }
        if(sharedOrder_) {
            borrowed_=view.bvh;
            borrowedParents_=view.parents;
            return;
        }
    }
#endif
    // Periodic copies can extend outside the generator's unit envelope.
    // They use an owned BVH in world coordinates, as do legacy generators.
    triangles_.resizeDiscard(n);
    normals_.resizeDiscard(n);
    pseudo_.resizeDiscard(n);
    vertexNormal_.resizeDiscard(initial_.size());
    boxes_.resizeDiscard(2*n-1);
    arrivals_.resizeDiscard(n-1);
    vertexNormal_.fillBytes(0);
    faceNormals<<<blocks(n),threads>>>(n,topology_.data(),ids,posed_.data(),triangles_.data(),
                                       normals_.data(),vertexNormal_.data());
    pseudonormals<<<blocks(n),threads>>>(n,topology_.data(),ids,neighbor_.data(),vertexNormal_.data(),
                                         normals_.data(),pseudo_.data());
    gpu::check(cudaGetLastError(),"update surface normals");
    surface::refitTriangles(bvh(),parents_.data(),arrivals_.data(),boxes_.data());
}
template<class T>
void MovingSurface::measure(Grid g,const Frame* frame,double eps,Boundary<T>* band) {
#if __has_include(<SurfaceProximity3D.cuh>)
    if(size_t(g.locations)>triangleHints_.size()) {
        // Grow in chunks so a small increase in the number of active
        // sites need not discard every hint on consecutive frames.
        triangleHints_.resizeDiscard(size_t(g.locations)+g.locations/8);
        hintCount_=0;
    }
#endif
    auto kernel=smoothSolid_ ? query<true,T> : query<false,T>;
    kernel<<<blocks(g.locations),threads>>>(g,bvh(),topology_.data(),reference_.sortedTriangleIds().data(),
                                             differentiated_.data(),frame,eps,mode(),neighbor_.data(),
                                             borrowedParents_ ? borrowedParents_ : parents_.data(),
                                             membrane_,periodicRoots_!=0,triangleHints_.data(),hintCount_,band,
                                             !referenceSheet_.empty() ? referenceSheet_.data() :
                                             membrane_ ? reference_.view().triangles : nullptr);
    if(!triangleHints_.empty()) hintCount_=g.locations;
    gpu::check(cudaGetLastError(),"query moving surface");
}
template void MovingSurface::measure(Grid,const Frame*,double,Boundary<double>*);
template void MovingSurface::measure(Grid,const Frame*,double,Boundary<Dual>*);
} // namespace arborflow::three
