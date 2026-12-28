#pragma once
#include "basis.cuh"
#include <arborflow/three/boundary.cuh>
#include <OctreeNeighbors.cuh>

namespace arborflow::three {
// Extrapolate the three velocity/distance samples to the wall.
template<class T>
__device__ Vec<T> wallSlope(Vec<T> a,Vec<T> m,Vec<T> z,double t) {
    return a-(m-a)*t+(z-m*2.+a)*(0.5*t*(t+1));
}

// Extend Q2 to a query location inside or just outside the leaf.
template<class T,class Field>
__device__ Field evaluateQ2(const Field* u,Vec<T> s) {
    T lx[3]={ (1-s.x)*(1-2*s.x), 4*s.x*(1-s.x), s.x*(2*s.x-1) };
    T ly[3]={ (1-s.y)*(1-2*s.y), 4*s.y*(1-s.y), s.y*(2*s.y-1) };
    T lz[3]={ (1-s.z)*(1-2*s.z), 4*s.z*(1-s.z), s.z*(2*s.z-1) };
    // Restriction to the z support plane is exact only if its
    // coordinate remains fixed along the requested derivative.
    int iz=__double2int_rn(2*value(s.z));
    bool slice=unsigned(iz)<3 && value(s.z)==.5*iz && tangent(s.z)==0;
    Field v{};
    #pragma unroll
    for(int z=0;z<3;z++) {
        int planeId=slice ? iz : z;
        Field plane{};
        for(int y=0;y<3;y++) {
            Field line{};
            for(int x=0;x<3;x++) line=line+u[x+3*y+9*planeId]*lx[x];
            plane=plane+line*ly[y];
        }
        if(slice) return plane;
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
template<class T,bool grouped=false,class Field=Vec<T>>
__device__ Field interpolate(Grid g,int resolution,const Field* u,Vec<T> x,
                             const T* support,bool& valid) {
    int base[3];
    Vec<T> blend;
    for(int a=0;a<3;a++) {
        auto t=x[a]*resolution-0.5;
        base[a]=int(floor(value(t)));
        T f=t-base[a];
        blend[a]=f*f*(3-2*f);
    }
    unsigned units=g.roots<<(g.unitLevel-1);
    unsigned step=units/resolution;
    int spanCount=g.zRoots()==g.roots ? resolution : int(g.zRoots())*(resolution/int(g.roots));
    Field sum{};
    T total=0;
    for(int q=grouped ? threadIdx.x%8 : 0;q<8;q+=grouped ? 8 : 1) {
        int id[3];
        T w=1;
        Vec<T> point;
        for(int a=0;a<3;a++) {
            int bit=(q>>a)&1;
            int index=base[a]+bit;
            id[a]=index;
            point[a]=x[a];
            // Apply only the integer shift to a periodic image. The
            // physical location and its tangent otherwise stay unchanged.
            int count=a==2 ? spanCount : resolution;
            if(unsigned(index)>=unsigned(count)) {
                id[a]=(index%count+count)%count;
                point[a]=x[a]+double(id[a]-index)/resolution;
            }
            w=w*(bit ? blend[a] : 1-blend[a]);
        }
        auto key=morton::encode(id[0]*step+step/2,id[1]*step+step/2,id[2]*step+step/2);
        int c=octree::findLeaf(g.codes,g.count,key);
        auto cell=g.cells[c];
        // Integer reciprocal of the unit-box dyadic cell width.
        double inverseH=double(g.roots<<(g.levels[c]-1));
        for(int a=0;a<3;a++) point[a]=(point[a]-cell.lo[a])*inverseH;
        if(support) w=w*support[c];
        if(value(w)>0) {
            sum=sum+evaluateQ2(u+nodes*c,point)*w;
            total=total+w;
        }
    }
    if constexpr(grouped) {
        total=sumEight(total);
        if constexpr(std::is_same_v<Field,T>) sum=sumEight(sum);
        else for(int a=0;a<3;a++) sum[a]=sumEight(sum[a]);
    }
    if(value(total)<1e-8) {
        valid=false;
        return {};
    }
    return sum*(1/total);
}
} // namespace arborflow::three
