#pragma once
#include "three/resolved/solver.cuh"
#include "three/wall_normal.cuh"
#include <cub/block/block_reduce.cuh>
#include <vector>

namespace channel_stats {
using namespace arborflow::three;
using namespace arborflow::three::resolved;

// Raw moments retain the contribution from shifts of the window mean.
struct Plane {
    double y,u,v,w,uu,vv,ww,uv,viscous,sgs,transport,area;
    __device__ Plane operator+(const Plane& b) const {
        return {y+b.y,u+b.u,v+b.v,w+b.w,uu+b.uu,vv+b.vv,ww+b.ww,uv+b.uv,
                viscous+b.viscous,sgs+b.sgs,transport+b.transport,area+b.area};
    }
};

// Number layers away from either plate. Core storage runs from the
// symmetry plane back to the 2:1 interface.
__device__ inline int layerId(Layout l,int top,int depth) {
    int f=l.fineLayers();
    return depth<f ? top*f+depth : 2*f+top*l.core+f+l.core-1-depth;
}

// Horizontal GLL quadrature. Average both sides of every interior face,
// weighted equally even when the two traces have different node counts.
__global__ void sample(Mesh m,const Point* velocity,const Point* flux,const Stress<double>* stress,
                       double nu,Plane* rows) {
    using Sum=cub::BlockReduce<Plane,threads>;
    __shared__ typename Sum::TempStorage storage;
    auto l=m.layout;
    int bin=blockIdx.x,n=l.fineLayers()+l.core;
    int traces=(bin>0 && bin<2*n && !(bin%2))?2:1;
    Plane local{};
    for(int top=0;top<2;top++) for(int t=0;t<traces;t++) {
        int offset=bin/2-(t || bin==2*n);
        int j=bin-2*offset;
        auto& cell=m.layers[layerId(l,top,offset)];
        for(int i=threadIdx.x;i<9*cell.nx*cell.nz;i+=threads) {
            int k=nodes*(cell.first+i/9)+node(1,top?2-j:j,i%3,i/3%3);
            double odd=top?-1.:1.;
            double a=weight(i%3)*weight(i/3%3)*cell.h.x*cell.h.z/(l.lx*l.lz*2*traces);
            double y=cell.lo+.5*(top?2-j:j)*cell.h.y;
            double u=velocity[k].x,v=odd*velocity[k].y,w=velocity[k].z;
            double grad=stress[k].tau.xy*odd/(nu+stress[k].eddy);
            local=local+Plane{a*(top?2.-y:y),a*u,a*v,a*w,a*u*u,a*v*v,a*w*w,a*u*v,
                              a*nu*grad,a*stress[k].eddy*grad,a*odd*flux[k].y*u,a};
        }
    }
    auto p=Sum(storage).Sum(local);
    if(threadIdx.x==0) rows[bin]=rows[bin]+p;
}

__global__ void average(Plane* rows,int n,int count) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    auto& a=rows[k];
    a.y/=count;a.u/=count;a.v/=count;a.w/=count;
    a.uu/=count;a.vv/=count;a.ww/=count;a.uv/=count;
    a.viscous/=count;a.sgs/=count;a.transport/=count;a.area/=count;
}

struct Budget {
    double volume,bulk,energy,weak,transport,div,speed,wall,cfl,diff,drag;
    __device__ Budget operator+(const Budget& b) const {
        return {volume+b.volume,bulk+b.bulk,energy+b.energy,weak+b.weak,transport+b.transport,div+b.div,
                fmax(speed,b.speed),fmax(wall,b.wall),fmax(cfl,b.cfl),fmax(diff,b.diff),0.};
    }
};
template<bool finish>
__global__ void measure(Mesh mesh,const Point* u,const Point* flux,const Stress<double>* stress,
                        double nu,double dt,double duration,Budget* partial,Budget* end,int groups) {
    using Sum=cub::BlockReduce<Budget,threads>;
    __shared__ typename Sum::TempStorage storage;
    Budget a{};
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(finish?groups:mesh.links.count*nodes);
        i+=blockDim.x*gridDim.x) {
        if constexpr(finish) a=a+partial[i];
        else {
            int c=i/nodes,k=i%nodes;
            auto& cell=mesh.layer(c);
            if(k==0) {
                auto b=negativeDivergence(mesh,u,c);
                for(double x:b.v)a.weak+=x*x/cell.volume;
            }
            double vol=cell.volume*mass(k),speed=dot(u[i],u[i]);
            a.volume+=vol;
            a.bulk+=u[i].x*vol;
            a.energy+=.5*vol*speed;
            a.speed=fmax(a.speed,speed);
            if(cell.fixed(k))a.wall=fmax(a.wall,speed);
            double dm=0,div=0,cfl=0;
            for(int d=0;d<3;d++) {
                int q=coordinate(k,d);
                cfl+=fabs(u[i][d])*cell.inv[d];
                for(int j=0;j<3;j++) {
                    int p=i+(j-q)*stride(d);
                    double s=deriv(q,j)*cell.inv[d];
                    dm+=s*flux[p][d];
                    if(d==1 && cell.wall && mesh.layout.cubicNormal)
                        s=WallNormalLine{1+cell.wall}.derivative(q,j)*cell.inv.y;
                    div+=s*u[p][d];
                }
            }
            a.cfl=fmax(a.cfl,cfl*dt);
            a.diff=fmax(a.diff,dt*(nu+stress[i].eddy)*dot(cell.inv,cell.inv));
            a.transport+=vol*dm*dm;
            a.div+=vol*div*div;
        }
    }
    auto b=Sum(storage).Sum(a);
    if(!threadIdx.x) {
        if constexpr(finish) {
            b.bulk/=b.volume; b.energy/=b.volume;
            b.transport=sqrt(b.transport/b.volume);
            b.weak=sqrt(b.weak/b.volume);
            b.div=sqrt(b.div/b.volume);
            b.speed=sqrt(b.speed); b.wall=sqrt(b.wall);
            // Half height, driving acceleration and friction velocity
            // units are all one in this pressure-driven benchmark.
            b.drag=duration>0. ? 1.-(b.bulk-end->bulk)/duration : 0.;
            *end=b;
        } else partial[blockIdx.x]=b;
    }
}

class Statistics {
    int n_,groups_,count_=0;
    gpu::DeviceArray<Plane> rows_;
    gpu::DeviceArray<Budget> partial_,end_{1};
public:
    explicit Statistics(Layout l) : n_(l.layers()+1),groups_(std::min(blocks(l.count()),512)),
                                    rows_(n_),partial_(groups_) {}
    const Stress<double>* collect(Solver<double>& flow) {
        if(!count_)rows_.fillBytes(0);
        ++count_;
        auto stress=flow.stress();
        sample<<<n_,threads>>>(flow.mesh(),flow.velocity(),flow.transport(),stress,
                                flow.physics().nu,rows_.data());
        gpu::check(cudaGetLastError(),"sample resolved planes");
        return stress;
    }
    Budget report(Solver<double>& flow,double duration) {
        auto m=flow.mesh();
        const auto* stress=flow.stress();
        auto p=flow.physics();
        measure<false><<<groups_,threads>>>(m,flow.velocity(),flow.transport(),stress,p.nu,p.dt,
                                            duration,partial_.data(),end_.data(),groups_);
        measure<true><<<1,threads>>>(m,flow.velocity(),flow.transport(),stress,p.nu,p.dt,
                                     duration,partial_.data(),end_.data(),groups_);
        gpu::check(cudaGetLastError(),"channel volume budget");
        return end_.download()[0];
    }
    std::vector<Plane> finish() {
        if(!count_)throw std::logic_error("empty window");
        average<<<blocks(n_),threads>>>(rows_.data(),n_,count_);
        gpu::check(cudaGetLastError(),"channel average");
        count_=0;
        return rows_.download();
    }
};
} // namespace channel_stats
