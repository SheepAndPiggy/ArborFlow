#pragma once
#include "three/sharp/overlap.cuh"
#include "fixture.cuh"

namespace sharp_test {
__global__ void band(octree::OcTreeDeviceView tree,int pattern,std::uint8_t* flags) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(unsigned(i)<tree.count) {
        auto b=octree::cellBox(tree.grid,tree.codes[i],tree.levels[i]);
        flags[i]=pattern==1 ? b.lo[0]<.46 && b.lo[1]<.62:b.hi[1]>.6 && b.lo[2]<.8;
    }
}

template<class T> struct Stack {
    using P=octree::PeriodicAxes;
    octree::OcTreeData tree;
    mesh3d::FacePatches3D patches;
    SlabMesh<T> mesh;
    gpu::DeviceArray<T> planes;
    Region<T> region;
    Stack(int roots,int pattern,Vec<T> n,const std::vector<T>& cuts,P periodic=P::None)
        :tree({{0,0,0},{1,1,1}},{1./roots,1./roots,1./roots},periodic) {
        auto t=tree.deviceView();
        for(int level=0;level<(pattern+1)/2;level++) {
            gpu::DeviceArray<std::uint8_t> flags(t.count);
            band<<<blocks(t.count),threads>>>(t,pattern%2?1:2,flags.data());
            tree.splitLeaves(flags.data());tree.balance();
            t=tree.deviceView();
        }
        planes.upload(cuts);
        Slab<T> s{n,planes.data(),int(cuts.size()-1)};
        region={t,s,mesh.build(t,patches.build(t),s)};
    }
};

template<class T> struct LayerSpace {
    Stack<T> grid;
    Aggregates<T> groups;
    ModalSpace<T> modes;
    arborflow::three::sharp::Gradient<T> matrix;
    Coupling<T> op;
    LayerSpace(int roots,int pattern,Vec<T> n,const std::vector<T>& cuts,bool cubic=true,
               octree::PeriodicAxes periodic=octree::PeriodicAxes::None)
        :grid(roots,pattern,n,cuts,periodic) {
        auto& a=grid.region;
        auto g=groups.build(a.tree,a.slab,a.fluid);
        op=matrix.build(modes.build(g,a.slab,{1.,0.,0.},a.slab.layers/2,cubic),true);
    }
};
} // namespace sharp_test
