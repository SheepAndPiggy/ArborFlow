#pragma once
#include "three/sharp/projection.cuh"
#include <vector>

namespace sharp_test {
using namespace arborflow::three;
using namespace arborflow::three::sharp;

__global__ void split(octree::OcTreeDeviceView tree,std::uint8_t* flags) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(unsigned(i)<tree.count) {
        auto b=octree::cellBox(tree.grid,tree.codes[i],tree.levels[i]);
        flags[i]=b.lo[0]<.5 && b.lo[2]<.5;
    }
}

template<class T> struct Fixture {
    using P=octree::PeriodicAxes;
    octree::OcTreeData tree;
    mesh3d::FacePatches3D patches;
    gpu::DeviceArray<T> dist;
    SlabMesh<T> mesh;
    Aggregates<T> agg;
    ModalSpace<T> basis;
    arborflow::three::sharp::Gradient<T> matrix;
    Space<T> space;
    Coupling<T> op;

    Fixture(int roots,Vec<T> normal,const std::vector<T>& cuts,bool cubic,P periodic=P::None,
            bool quadratic=false)
        :tree({{0,0,0},{1,1,1}},{1./roots,1./roots,1./roots},periodic) {
        auto g=tree.deviceView();
        gpu::DeviceArray<std::uint8_t> flags(g.count);
        split<<<blocks(g.count),threads>>>(g,flags.data());
        tree.splitLeaves(flags.data());tree.balance();g=tree.deviceView();
        dist.upload(cuts);
        Slab<T> slab{normal,dist.data(),int(cuts.size()-1)};
        auto pieces=mesh.build(g,patches.build(g),slab);
        auto groups=agg.build(g,slab,pieces);
        space=basis.build(groups,slab,{1.,0.,0.},slab.layers/2,cubic);
        op=matrix.build(space,quadratic);
    }
};
template<class T>
std::vector<T> copy(const T* array,std::size_t n) {
    std::vector<T> v(n);
    gpu::check(cudaMemcpy(v.data(),array,sizeof(T)*n,cudaMemcpyDeviceToHost),"read test data");
    return v;
}
} // namespace sharp_test
