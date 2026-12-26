#pragma once
#include "basis.cuh"
#include <diffibm/three/boundary.cuh>
#include <OctreeNeighbors.cuh>

namespace diffibm::three {
// Extend Q2 to a query location inside or just outside the leaf.
template<class T>
__device__ Vec<T> evaluateQ2(const Vec<T>* u,Vec<T> s) {
    T lx[3]={ (1-s.x)*(1-2*s.x), 4*s.x*(1-s.x), s.x*(2*s.x-1) };
    T ly[3]={ (1-s.y)*(1-2*s.y), 4*s.y*(1-s.y), s.y*(2*s.y-1) };
    T lz[3]={ (1-s.z)*(1-2*s.z), 4*s.z*(1-s.z), s.z*(2*s.z-1) };
    Vec<T> v{};
    for(int z=0;z<3;z++) {
        Vec<T> plane{};
        for(int y=0;y<3;y++) {
            Vec<T> line{};
            for(int x=0;x<3;x++) line=line+u[x+3*y+9*z]*lx[x];
            plane=plane+line*ly[y];
        }
        v=v+plane*lz[z];
    }
    return v;
}

// One aligned group computes a wall probe. All lanes use the same
// denominator, including when a subset of the DG traces is masked.
__device__ inline double sumEight(double x) {
    unsigned mask=0xffu<<(threadIdx.x%32/8*8);
    for(int d=1;d<8;d*=2) x+=__shfl_xor_sync(mask,x,d,8);
    return x;
}
__device__ inline Dual sumEight(Dual x) { return {sumEight(x.v),sumEight(x.d)}; }

// The fine-lattice centres locate up to eight actual octree polynomials.
// No fine-lattice array is allocated. A C1 partition of unity across cell
// boundaries keeps probe evaluations differentiable at stencil changes.
template<class T,bool grouped=false>
__device__ Vec<T> interpolate(Grid g,int resolution,const Vec<T>* u,Vec<T> x,
                             const T* support,bool& valid) {
    int base[3];
    Vec<T> offset,blend;
    for(int a=0;a<3;a++) {
        auto t=x[a]*resolution-0.5;
        base[a]=int(floor(value(t)));
        offset[a]=t-base[a];
        blend[a]=offset[a]*offset[a]*(3-2*offset[a]);
    }
    unsigned units=g.roots<<(g.unitLevel-1);
    unsigned step=units/resolution;
    Vec<T> sum{};
    T total=0;
    for(int q=grouped ? threadIdx.x%8 : 0;q<8;q+=grouped ? 8 : 1) {
        int id[3];
        T w=1;
        Vec<T> point;
        for(int a=0;a<3;a++) {
            int bit=(q>>a)&1;
            id[a]=((base[a]+bit)%resolution+resolution)%resolution;
            w=w*(bit ? blend[a] : 1-blend[a]);
            point[a]=(id[a]+0.5+offset[a]-bit)/resolution;
        }
        auto key=morton::encode(id[0]*step+step/2,id[1]*step+step/2,id[2]*step+step/2);
        int c=octree::findLeaf(g.codes,g.count,key);
        auto cell=g.cells[c];
        for(int a=0;a<3;a++) point[a]=(point[a]-cell.lo[a])/cell.h;
        if(support) w=w*support[c];
        if(value(w)>0) {
            sum=sum+evaluateQ2(u+nodes*c,point)*w;
            total=total+w;
        }
    }
    if constexpr(grouped) {
        total=sumEight(total);
        for(int a=0;a<3;a++) sum[a]=sumEight(sum[a]);
    }
    if(value(total)<1e-8) {
        valid=false;
        return {};
    }
    return sum*(1/total);
}
} // namespace diffibm::three
