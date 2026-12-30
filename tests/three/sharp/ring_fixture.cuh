#pragma once
#include "fixture.cuh"
#include "three/sharp/rings.cuh"
#include "three/sharp/overlap.cuh"

namespace sharp_test {
__global__ void markRing(octree::OcTreeDeviceView t,int d,std::uint8_t* flags) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<t.count) {
        auto b=octree::cellBox(t.grid,t.codes[i],t.levels[i]);
        flags[i]=b.lo[(d+1)%3]<.48 && b.lo[(d+2)%3]<.75;
    }
}

template<class T> struct Annulus {
    octree::OcTreeData tree;
    mesh3d::FacePatches3D patches;
    RingMesh<T> mesh;
    gpu::DeviceArray<T> radius;
    Rings<T> rings;
    Mesh<T> cut;
    std::size_t split=0;
    Annulus(int n,int axis,T x,T y,const std::vector<T>& radii,bool refine=true,int axial=2,bool resolve=false)
        :tree({{0,0,0},{1,1,1}},{1./(axis==0?axial:n),1./(axis==1?axial:n),1./(axis==2?axial:n)},
              octree::PeriodicAxes(1u<<axis)) {
        auto t=tree.deviceView();
        if(refine) {
            gpu::DeviceArray<std::uint8_t> mask(t.count);
            markRing<<<blocks(t.count),threads>>>(t,axis,mask.data());
            tree.splitLeaves(mask.data());tree.balance();t=tree.deviceView();
        }
        Vec<T> centre{};
        centre[(axis+1)%3]=x;centre[(axis+2)%3]=y;
        radius.upload(radii);
        rings={centre,axis,radius.data(),int(radii.size()-1)};
        if(resolve)for(int pass=0;pass<8;pass++) {
            auto count=tree.splitLeaves(mesh.markDisconnected(t,rings));
            if(!count)break;
            split+=count;
            tree.balance();t=tree.deviceView();
        }
        cut=mesh.build(t,patches.build(t),rings);
    }
    Region<T> region() {return {tree.deviceView(),{},cut,rings};}
};

template<class T> struct RingSpace {
    Annulus<T> channel;
    Aggregates<T> groups;
    ModalSpace<T> modal;
    Space<T> s;
    RingSpace(int n,int axis,T x,T y,const std::vector<T>& radii,bool refine=true,int axial=2,
              double threshold=.2,bool rotating=false,bool resolve=false,RingBand band=RingBand::Quadratic)
        :channel(n,axis,x,y,radii,refine,axial,resolve) {
        auto g=groups.build(channel.tree.deviceView(),channel.rings,channel.cut,threshold);
        s=modal.build(g,channel.rings,channel.rings.layers/2,rotating,band);
    }
};
} // namespace sharp_test
