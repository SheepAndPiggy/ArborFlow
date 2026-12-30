#pragma once
#include "fixture.cuh"
#include "three/sharp/plate.cuh"
#include <RootSpacing.hpp>
#include <cmath>
#include <type_traits>

namespace sharp_test {
using arborflow::Dual;

template<class T>
T seed(double x,double dx) {
    if constexpr(std::is_same_v<T,Dual>)return {x,dx};
    return x;
}

// The exact plane and the two input triangles use the same world pose.
// The triangulation only drives surface refinement and the independent
// geometric check. The fluid does not inherit the artificial diagonal.
template<class T> struct PlateGrid {
    octree::OcTreeData tree;
    mesh3d::FacePatches3D patches;
    mesh::Geometry surface;
    gpu::DeviceArray<T> cut;
    PlateMesh<T> geometry;
    Plate<T> plate;
    Slab<T> layers;
    Mesh<T> fluid;
    T centre,level;
    double span;
    PlateGrid(int n,int axis,double theta,double offset,double length,int depth,
              double band,double h=0.,bool skew=false)
        :tree({{0,0,0},{1,1,1}},{mesh::rootSpacing(1.,axis==0?2:n),mesh::rootSpacing(1.,axis==1?2:n),
              mesh::rootSpacing(1.,axis==2?2:n)},skew?octree::PeriodicAxes::None:octree::PeriodicAxes(1u<<axis)) {
        int x=(axis+1)%3,y=(axis+2)%3;
        constexpr double turn=.17,shift=-.031,stretch=.063;
        theta+=turn*h;offset+=shift*h;length+=stretch*h;
        double c=std::cos(theta),s=std::sin(theta);
        double pitch=skew?.213:0.,bank=skew?-.167:0.;
        double cp=std::cos(pitch),sp=std::sin(pitch),cb=std::cos(bank),sb=std::sin(bank);
        Point u{},v{},w{};
        u[x]=-s*cp;u[y]=c*cp;u[axis]=-sp;
        v[x]=c*cb-s*sp*sb;v[y]=s*cb+c*sp*sb;v[axis]=cp*sb;
        w[x]=-s*sp*cb-c*sb;w[y]=c*sp*cb-s*sb;w[axis]=cp*cb;
        span=1./w[axis];
        auto direction=[&](Point p) {
            Vec<T> a{};
            a[x]=seed<T>(p[x],-turn*p[y]);a[y]=seed<T>(p[y],turn*p[x]);a[axis]=p[axis];
            return a;
        };
        auto normal=direction(u),tangent=direction(v);
        double d=.5*(u.x+u.y+u.z)+offset,b=.5*(v.x+v.y+v.z);
        double dd=.5*turn*(u[x]-u[y])+shift,db=.5*turn*(v[x]-v[y]);
        centre=seed<T>(b,db);level=seed<T>(d,dd);
        cut.upload({-3.,seed<T>(d-2.5*band,dd),seed<T>(d-band,dd),level,
                    seed<T>(d+band,dd),seed<T>(d+2.5*band,dd),3.});
        layers={normal,cut.data(),6};
        plate={3,tangent,seed<T>(b-.5*length,db-.5*stretch),seed<T>(b+.5*length,db+.5*stretch)};
        for(int k=0;k<4;k++) {
            double t=(k==1 || k==2?.5:-.5)*length;
            double z=k<2?0.:1.;
            double along=(z-.5-offset*u[axis]-t*v[axis])*span;
            Point p{};
            for(int j=0;j<3;j++)p[j]=.5+offset*u[j]+t*v[j]+along*w[j];
            p[axis]=z;
            surface.positions.push_back({p.x,p.y,p.z});
        }
        surface.triangles={{0,2,1},{0,3,2}};
        surface::SurfaceData shape(surface);
        tree.refineToSurface(shape,octree::kBaseLevel+depth);
        tree.balance();
        auto treeView=tree.deviceView();
        fluid=geometry.build(treeView,patches.build(treeView),layers,plate);
    }
};
} // namespace sharp_test
