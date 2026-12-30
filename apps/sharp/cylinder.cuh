#pragma once
#include "three/sharp/advance.cuh"
#include <RootSpacing.hpp>
#include <cmath>
#include <vector>

namespace cylinder {
using namespace arborflow::three;
using namespace arborflow::three::sharp;

// Schäfer–Turek two-dimensional geometry, extruded periodically. The
// background is a full 3D octree, including smaller leaves in the wake.
constexpr double length=2.2,height=.41,span=.1,cx=.2,cy=.2,radius=.05,viscosity=.001;

__global__ void mark(octree::OcTreeDeviceView tree,int pass,std::uint8_t* flags) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=tree.count)return;
    auto b=octree::cellBox(tree.grid,tree.codes[i],tree.levels[i]);
    double x=fmax(0.,fmax(b.lo[0]-cx,cx-b.hi[0]));
    double y=fmax(0.,fmax(b.lo[1]-cy,cy-b.hi[1]));
    double reach=radius+.08/(1<<pass);
    bool wake=!pass && b.hi[0]>=cx && b.lo[0]<.55 && y<.1;
    flags[i]=tree.levels[i]==pass+1 && (x*x+y*y<reach*reach || wake);
}

template<class T> struct Domain {
    octree::OcTreeData tree;
    mesh3d::FacePatches3D patches;
    RingMesh<T> mesh;
    Aggregates<T> group;
    ModalSpace<T> modal;
    arborflow::three::sharp::Gradient<T> gradient;
    gpu::DeviceArray<T> radiusTable;
    Coupling<T> op;
    Domain(int rows,int levels,const std::vector<T>& radii,double threshold,bool recovery,bool rotating=false,
           RingBand band=RingBand::Quadratic)
        :tree({{0.,0.,0.},{length,height,span}},
              {mesh::rootSpacing(length,6*rows),mesh::rootSpacing(height,rows),span},octree::PeriodicAxes::Z) {
        for(int pass=0;pass<levels;pass++) {
            auto a=tree.deviceView();
            gpu::DeviceArray<std::uint8_t> flags(a.count);
            mark<<<blocks(a.count),threads>>>(a,pass,flags.data());
            tree.splitLeaves(flags.data());
        }
        tree.balance();
        auto a=tree.deviceView();
        radiusTable.upload(radii);
        Rings<T> layers{{cx,cy,0.},2,radiusTable.data(),int(radii.size()-1),1};
        auto faces=mesh.build(a,patches.build(a),layers);
        auto cells=group.build(a,layers,faces,threshold);
        auto space=modal.build(cells,layers,layers.layers-1,rotating,band);
        op=gradient.build(space,recovery);
    }
};

// Give the initialization a divergence-free detour around the cylinder.
// The same callback gives the exact parabolic inlet and stationary
// channel walls because the blend has compact support in the interior.
template<class T> struct Inlet {
    T peak,R;
    __device__ Vec<T> velocity(Vec<T> x,double) const {
        T a=x.x-cx,b=x.y-cy;
        T s=a*a+b*b,d=.18*.18-R*R;
        T u=4.*peak*x.y*(height-x.y)/(height*height);
        T h=(s-R*R)/d;
        if(value(h)>=1.)return {u,0.,0.};
        T psi=4.*peak*(.5*height*(x.y*x.y-cy*cy)-(x.y*x.y*x.y-cy*cy*cy)/3.)/(height*height);
        T q=1.-h;
        T f=1.-q*q*q*q*(1.+4.*h);
        T g=40.*psi*h*q*q*q/d;
        return {u*f+g*b,-g*a,0.};
    }
    __device__ Vec<T> rate(Vec<T>,double) const {return {};}
    __device__ Vec<T> force(Vec<T>,double) const {return {};}
};
} // namespace cylinder
