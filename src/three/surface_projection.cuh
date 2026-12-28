#pragma once
#include <arborflow/three/types.cuh>
#include <SurfaceData.hpp>
#include <cfloat>

namespace arborflow::three::surface_detail {
__device__ inline Point normalized(Point v) { return v*(1./sqrt(dot(v,v))); }
__device__ inline Point load(const double* p) { return {p[0],p[1],p[2]}; }
__device__ inline int index(mesh::Triangle t,int k) {
    return k==0 ? t.v0 : k==1 ? t.v1 : t.v2;
}
// SurfaceData feature ordering: AB, AC, BC. Follow the oriented boundary
// AB, CA, BC so a matched edge must have the opposite orientation.
__device__ inline int start(int e) { return e==0 ? 0 : e==1 ? 2 : 1; }

// If the query remains on an edge or vertex, the material normal
// can rotate even though the distance is identically zero. Follow the
// incident faces in the original topology. Open fans need both walks.
__device__ __noinline__ Point contactDerivative(int first,int feature,const mesh::Triangle* faces,
                                                  const unsigned* ids,const Tangent* points,
                                                  const int* adjacent,int faceCount,Point n) {
    auto contribution=[&](int i,int corner,bool weighted) {
        auto f=faces[ids[i]];
        auto x=points[index(f,corner)];
        auto u=points[index(f,(corner+1)%3)]-x,v=points[index(f,(corner+2)%3)]-x;
        auto a=cross(u,v);
        auto len=root(dot(a,a));
        Dual scale=1.;
        if(weighted) {
            auto d=dot(u,v);
            scale={atan2(len.v,d.v),(d.v*len.d-len.v*d.d)/(len.v*len.v+d.v*d.v)};
        }
        return a*(scale/len);
    };
    Tangent sum{};
    if(feature>=surface::FeatureEdgeAB) {
        int other=adjacent[3*first+feature-surface::FeatureEdgeAB];
        sum=contribution(first,0,false);
        if(other!=first)sum=sum+contribution(other,0,false);
    } else {
        int vertex=index(faces[ids[first]],feature);
        bool closed=false;
        for(int pass=0;pass<2 && !closed;pass++) {
            int i=first,j=feature;
            for(int k=0;k<faceCount;k++) {
                if(!pass || i!=first)sum=sum+contribution(i,j,true);
                int e=pass ? (j+2)%3 : j;
                int other=adjacent[3*i+start(e)];
                if(other==first && other!=i) { closed=true;break; }
                if(other==i)break;
                auto f=faces[ids[other]];
                i=other;
                j=f.v0==unsigned(vertex)?0:f.v1==unsigned(vertex)?1:2;
            }
        }
    }
    auto v=value(sum),d=tangent(sum);
    return (d-n*dot(d,n))*(1./sqrt(dot(v,v)));
}

// Differentiate the active nearest feature. A change of nearest feature,
// edge ties and the medial axis are nonsmooth geometric events.
__device__ inline Dual distanceNormal(surface::LbvhView view,const mesh::Triangle* topology,
                               const unsigned* ids,const Tangent* p,const double* point,
                               const surface::NearestResult& nearest,Tangent& n,
                               const int* adjacent=nullptr,int feature=-1) {
    int i=nearest.triangle;
    auto t=topology[ids[i]];
    double q[3];
    if(feature<0)feature=surface::closestPointOnTriangle(view.triangles[i],point,q);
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
        auto a=normalized(load(view.pseudoNormals[i].n[feature]));
        auto da=adjacent ? contactDerivative(i,feature,topology,ids,p,adjacent,view.triangleCount,a) : Point{};
        n={{a.x,da.x},{a.y,da.y},{a.z,da.z}};
        return dot(dx,n);
    }
    Dual d=nearest.sign*root(dot(dx,dx));
    n=dx*(1/d);
    return d;
}

// Width is an angular tolerance times distance. It tends to zero
// with the bend. Both the angle and the width are differentiated.
__device__ inline Dual transitionWidth(Dual change,Dual d) {
    constexpr double angle=.001;
    return (d.v<0 ? -d : d)*angle*root(change/(change+16*angle*angle));
}
// C2 continuation of |r|/2 inside [-1,1].
__device__ inline Dual halfAbs(Dual r) {
    auto q=r*r;
    return (3.+q*(6.-q))/16.;
}

// The nearest triangle alone cannot distinguish a panel diagonal
// from a bend, or a moving straight rim from a pre-existing corner.
// IDs in adjacent and sheet refer to the fixed reference BVH order.
struct BendProjection {
    surface::LbvhView view;
    const mesh::Triangle* topology;
    const unsigned* ids;
    const Tangent* vertices;
    const int* adjacent;
    const surface::TriangleD* sheet; // null for closed solids

    __device__ Point original(int i) const {
        const auto& f=sheet[i];
        return normalized(cross(load(f.v[1])-load(f.v[0]),load(f.v[2])-load(f.v[0])));
    }
    __device__ bool coplanar(int i,int j) const {
        auto d=original(i)-original(j);
        return dot(d,d)<=1.e-20;
    }
    __device__ Tangent normal(int i) const {
        auto t=topology[ids[i]];
        auto m=cross(vertices[t.v1]-vertices[t.v0],vertices[t.v2]-vertices[t.v0]);
        return m*(1/root(dot(m,m)));
    }
    __device__ int feature(int i,const double* p) const {
        double q[3];
        return surface::closestPointOnTriangle(view.triangles[i],p,q);
    }
    __device__ bool rim(int i,int kind,int vertex,Point& direction) const {
        int e=kind-surface::FeatureEdgeAB;
        if(unsigned(e)>=3 || adjacent[3*i+e]!=i) return false;
        int j=start(e),m=(j+1)%3;
        auto t=topology[ids[i]];
        if(index(t,j)!=vertex && index(t,m)!=vertex) return false;
        direction=normalized(load(sheet[i].v[m])-load(sheet[i].v[j]));
        if(index(t,j)!=vertex) direction=-direction;
        return true;
    }
    __device__ bool compatible(int i,int j,int vertex,const double* p) const {
        int k=feature(i,p),l=feature(j,p);
        if(k==surface::FeatureFace && l==surface::FeatureFace) return true;
        Point u,v;
        return rim(i,k,vertex,u) && rim(j,l,vertex,v) && dot(u+v,u+v)<=1.e-20;
    }

    // A straight rim parallel to the reference span can slide past
    // its endpoint. Round only the direction of its background ray.
    __device__ bool endpoint(int face,int corner,int other,const double* p,Dual d,Tangent& n) const {
        auto arm=load(sheet[face].v[other])-load(sheet[face].v[corner]);
        if(arm.x!=0 || arm.y!=0) return false;
        auto t=topology[ids[face]];
        auto u=vertices[index(t,corner)],v=vertices[index(t,other)]-u;
        v=v*(1/root(dot(v,v)));
        auto off=Tangent{p[0],p[1],p[2]}-u;
        auto change=v.x*v.x+v.y*v.y;
        if(change.v<1.e-20) return false;
        auto w=transitionWidth(change,d),a=dot(off,v);
        if(fabs(a.v)>=w.v) return false;
        auto ray=off-v*(.5*a+w*halfAbs(a/w));
        n=ray*((d.v<0 ? -1. : 1.)/root(dot(ray,ray)));
        return true;
    }

    // A single nearest point moves between a face and a station
    // edge on the convex side. Keep its exact distance.
    __device__ void convex(int first,const double* p,const surface::NearestResult& near,
                           Dual d,Tangent& n) const {
        const auto& tri=view.triangles[first];
        int edge=-1;
        for(int j=0;j<3;j++) {
            int k=start(j);
            if(tri.v[k][2]==tri.v[(k+1)%3][2] &&
               fabs(tri.v[k][2]-near.point[2])<.002*near.distance) { edge=j;break; }
        }
        if(edge<0) return;
        int kind=feature(first,p);
        if(kind!=surface::FeatureFace && kind!=edge+3) return;
        int second=adjacent[first*3+edge];
        auto a=normal(first),b=normal(second);
        if(!coplanar(first,second) || dot(a,b).v<.99) return;
        Dual change=dot(a-b,a-b);
        if(first==second) {
            auto dz=a.z-original(first).z;
            change=dz*dz;
        }
        if(change.v<1.e-20) return;
        auto width=transitionWidth(change,d);
        auto f=topology[ids[first]];
        int j=start(edge);
        auto x=vertices[index(f,j)],e=vertices[index(f,(j+1)%3)]-x;
        e=e*(1/root(dot(e,e)));
        auto off=Tangent{p[0],p[1],p[2]}-x;
        int sides=first==second || kind==surface::FeatureFace ? 1 : 2;
        for(int side=0;side<sides;side++) {
            auto m=side ? b : a;
            auto t=cross(m,side ? -e : e);
            auto v=dot(off,t);
            if(fabs(v.v)>=width.v || dot(n,m).v<.99999) continue;
            auto radial=.5*v-width*halfAbs(v/width);
            auto sum=m+t*(radial/dot(off,m));
            n=sum*(1/root(dot(sum,sum)));
            return;
        }
    }

    // On the concave side two distinct projections can compete. Use
    // a compact smooth minimum only for a bend of a flat sheet. The
    // weight of the second normal is its partial derivative at fixed
    // width. The signed width preserves the side of the material sheet.
    __device__ bool pair(int first,int face,int vertex,const double* p,
                         surface::NearestResult near,bool aligned,Dual& d,Tangent& n) const {
        near.triangle=face;
        Tangent other;
        auto distance=distanceNormal(view,topology,ids,vertices,p,near,other);
        if(dot(n,other).v<.99) return false;
        bool tie=aligned && fabs(d.v-distance.v)<=32*DBL_EPSILON;
        auto delta=n-other;
        auto width=.0625*(d+distance)*dot(delta,delta);
        if(!tie && (!sheet || fabs(width.v)<=32*DBL_EPSILON ||
                    fabs(distance.v-d.v)>=fabs(width.v))) return false;
        if(sheet && (!coplanar(first,face) || (!tie && !compatible(first,face,vertex,p)))) return false;
        auto mid=(d+distance)*.5;
        if(sheet && fabs(width.v)>32*DBL_EPSILON) {
            auto r=tie ? Dual(0) : (distance-d)/width;
            d=mid-width*halfAbs(r);
            auto sum=n-delta*(.25*(2+r)*(1-r)*(1-r));
            n=sum*(1/root(dot(sum,sum)));
        } else {
            auto sum=n+other;
            n=sum*(1/root(dot(sum,sum)));
            d=mid;
        }
        return true;
    }

    // The two closest triangles can share only one vertex. Follow
    // oriented edges and reverse once when an open fan terminates.
    __device__ void apply(const double* p,const surface::NearestResult& near,
                          double zmin,double zmax,Dual& d,Tangent& n) const {
        int first=near.triangle;
        const auto& tri=view.triangles[first];
        for(int j=0;j<3;j++) {
            double z=tri.v[j][2];
            bool aligned=fabs(z-p[2])<=8*DBL_EPSILON;
            // For n1.n2 >= .99 the eligible feet are less than
            // .15 distances apart, with their common station between.
            if(!aligned && (!sheet || fabs(z-near.point[2])>.15*near.distance)) continue;
            double side=(tri.v[0][2]-z)+(tri.v[1][2]-z)+(tri.v[2][2]-z);
            if(fabs(side)<=32*DBL_EPSILON) continue;
            int vertex=index(topology[ids[first]],j);
            int face=first,corner=j;
            bool reverse=false;
            for(int ring=0;ring<=view.triangleCount;ring++) {
                int edge=start(reverse ? (corner+2)%3 : corner);
                int next=adjacent[3*face+edge];
                if(next==face) {
                    if(sheet && (fabs(z-zmin)<=8*DBL_EPSILON || fabs(z-zmax)<=8*DBL_EPSILON) &&
                       fabs(z-near.point[2])<.002*near.distance) {
                        int f=feature(first,p);
                        bool touches=f==j || (face==first && f==edge+3);
                        if(touches && endpoint(face,corner,(corner+(reverse?2:1))%3,p,d,n)) return;
                    }
                    if(reverse) break;
                    face=first;
                    corner=j;
                    reverse=true;
                    continue;
                }
                if(next==first) break;
                face=next;
                auto t=topology[ids[face]];
                corner=t.v0==unsigned(vertex) ? 0 : t.v1==unsigned(vertex) ? 1 : 2;
                const auto& a=view.triangles[face];
                double other=(a.v[0][2]-z)+(a.v[1][2]-z)+(a.v[2][2]-z);
                if(other*side<0 && pair(first,face,vertex,p,near,aligned,d,n)) return;
            }
        }
        if(sheet) convex(first,p,near,d,n);
    }
};
} // namespace arborflow::three::surface_detail
