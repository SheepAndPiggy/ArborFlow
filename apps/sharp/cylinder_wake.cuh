#pragma once
#include "cylinder.cuh"
#include <OctreeNeighbors.cuh>
#include <cfloat>

namespace cylinder {
// A span-averaged horizontal cut downstream of the cylinder. A single
// crossing is a useful proxy for DFG La in the steady case only.
constexpr int probes=8000;
constexpr double spacing=8.*radius/probes;
// The DFG transverse velocity probe is at x=0.5, five radii behind
// the rear stagnation point. The first station is already one dx away.
static_assert(probes%8==0);
constexpr int wakeProbe=5*probes/8-1;
struct WakePoint {
    double u,v;
    int group;
};
struct Wake {
    double length,jump;
    int pockets,crossesGroup;
    double probeV;
};

__global__ void centreline(octree::OcTreeDeviceView tree,Space<double> s,const Field<double>* field,
                           const double* radii,int layers,WakePoint* line) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=probes)return;
    double d=(i+1)*spacing,x=cx+radius+d;
    auto& mesh=s.domain.mesh;
    int layer=0;
    // For samples exactly on a radial or background subface take the
    // downstream trace. The mesh in this benchmark is extruded along Z.
    double right=x+32.*DBL_EPSILON;
    while(layer+1<layers && right-cx>=radii[layer+1])++layer;
    double u=0.,v=0.,z=tree.grid.origin[2];
    int group=-1;
    while(z<tree.grid.upper[2]) {
        unsigned leaf=octree::locateLeaf(tree,{right,cy,z});
        if(leaf>=tree.count){group=-1;break;}
        auto b=octree::cellBox(tree.grid,tree.codes[leaf],tree.levels[leaf]);
        int j=mesh.leafStart[leaf],end=mesh.leafStart[leaf+1];
        while(j<end && mesh.cells[j].layer!=layer)++j;
        if(j==end || b.hi[2]<=z){group=-1;break;}
        int c=s.domain.group[j];
        if(group<0)group=c;
        auto& a=s.mass[c].chart;
        double h=b.hi[2]-z;
        for(int k=0;k<2;k++) {
            auto xi=a.local({x,cy,z+h*(k?.7886751345948129:.21132486540518713)});
            auto velocity=evaluate(field[c],xi,a.grad,false).u;
            u+=.5*h*velocity.x;
            v+=.5*h*velocity.y;
        }
        z=b.hi[2];
    }
    line[i]={u/span,v/span,group};
}

__global__ void measureWake(const WakePoint* line,Wake* output) {
    __shared__ int end[threads],count[threads];
    int i=threadIdx.x,k=-1,n=0;
    for(int j=i;j<probes;j+=threads) {
        if(line[j].group<0 || !isfinite(line[j].u) || !isfinite(line[j].v))k=probes;
        else if(line[j].u<0.) {
            if(k<j)k=j;
            if(!j || line[j-1].u>=0.)++n;
        }
    }
    end[i]=k;count[i]=n;
    for(int h=threads/2;h;h/=2) {
        __syncthreads();
        if(i<h) {
            if(k<end[i+h])k=end[i+h];
            n+=count[i+h];
            end[i]=k;count[i]=n;
        }
    }
    if(i)return;
    Wake w{0.,0.,n,0,line[wakeProbe].v};
    if(k==probes)w.pockets=-1;
    else if(k==probes-1)w.length=-1.;
    else if(k>=0) {
        auto a=line[k],b=line[k+1];
        w.jump=b.u-a.u;
        w.crossesGroup=a.group!=b.group;
        w.length=spacing*(k+1-a.u/w.jump);
    }
    *output=w;
}
} // namespace cylinder
