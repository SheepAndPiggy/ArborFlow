#pragma once
#include "three/basis.cuh"
#include <cub/block/block_reduce.cuh>

namespace channel_model {
using namespace arborflow::three;

// Resolve the reported peak of W by side of the wall and retain U and M
// at that very location. A ghost spike need not appear in the fluid.
struct Peak {
    double maximum,ghost,first,outer,projection,flux,dh;
    int layer,index;
    __device__ Peak operator+(const Peak& b) const {
        auto a=maximum>b.maximum || (maximum==b.maximum && index<b.index) ? *this : b;
        a.ghost=fmax(ghost,b.ghost);
        a.first=fmax(first,b.first);
        a.outer=fmax(outer,b.outer);
        return a;
    }
};
template<bool finish>
__global__ void findPeak(Grid g,const Point* w,const Point* u,const Point* m,int n,Peak* rows,int count) {
    using Sum=cub::BlockReduce<Peak,threads>;
    __shared__ typename Sum::TempStorage storage;
    Peak top{};
    for(int k=blockIdx.x*threads+threadIdx.x;k<count;k+=gridDim.x*threads) {
        if constexpr(finish) top=top+rows[k];
        else {
            auto cell=g.cells[k/nodes];
            double d=(.25-fabs(cell.node(k%nodes).y-.5))*n;
            int layer=__double2int_rn((.25-fabs(cell.lo.y+.5*cell.h-.5))*2*n);
            double v=dot(w[k],w[k]);
            if(layer<0) top.ghost=fmax(top.ghost,v);
            else if(layer==1) top.first=fmax(top.first,v);
            else top.outer=fmax(top.outer,v);
            if(v>top.maximum) {
                top.maximum=v;
                top.projection=dot(u[k],u[k]);
                top.flux=dot(m[k],m[k]);
                top.dh=d;
                top.layer=layer;
                top.index=k;
            }
        }
    }
    auto result=Sum(storage).Sum(top);
    if(!threadIdx.x) rows[finish ? count : blockIdx.x]=result;
}

inline Peak peak(Grid g,const Point* w,const Point* u,const Point* m,int n,gpu::DeviceArray<Peak>& rows) {
    int count=int(rows.size())-1;
    findPeak<false><<<count,threads>>>(g,w,u,m,n,rows.data(),g.count*nodes);
    findPeak<true><<<1,threads>>>(g,w,u,m,n,rows.data(),count);
    Peak result{};
    gpu::check(cudaMemcpy(&result,rows.data()+count,sizeof(result),cudaMemcpyDeviceToHost),"channel peak");
    return result;
}

struct Moments {
    double area,u,v,w,uu,vv,ww,uv,viscous,sgs;
};
// Integrate a plane through each leaf at fixed y. Each end trace has
// half the weight so both sides of a nonmatching face participate.
// Reflect the top half with the correct parity of v and uv.
__global__ void planes(Grid g,const Point* field,const Stress<double>* stress,
                       int n,double ut,double nu,Moments* sums) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    auto cell=g.cells[c];
    int start=__double2int_rn(2*n*cell.lo.y);
    int span=__double2int_rn(2*n*cell.h);
    for(int s=0;s<=span;s++) {
        int t=start+s,idx=n/2-abs(t-n);
        if(idx<0) continue;
        // Sample only the fluid trace on a wall. Averaging with the
        // ghost-side trace would bias the reported viscous stress.
        if(idx==0 && (t<n ? s==span : s==0)) continue;
        double y=double(s)/span;
        double weightY=idx>0 && (s==0 || s==span) ? .5 : 1.;
        double odd=t<n ? 1. : t>n ? -1. : 0.;
        Moments m{};
        for(int i=0;i<9;i++) {
            Point v{};
            double viscous=0,sgs=0;
            for(int j=0;j<3;j++) {
                int k=nodes*c+node(1,j,i%3,i/3);
                double b=basis(j,y);
                v=v+field[k]*b;
                // Split before interpolating. The channel has nu>0.
                double grad=b*stress[k].tau.xy/(nu+stress[k].eddy);
                viscous+=nu*grad;
                sgs+=stress[k].eddy*grad;
            }
            v=v*(1./ut);
            double w=cell.h*cell.h*weight(i%3)*weight(i/3)*weightY;
            m.area+=w;
            m.u+=w*v.x; m.v+=w*odd*v.y; m.w+=w*v.z;
            m.uu+=w*v.x*v.x; m.vv+=w*v.y*v.y; m.ww+=w*v.z*v.z;
            m.uv+=w*odd*v.x*v.y;
            m.viscous+=w*odd*viscous/(ut*ut);
            m.sgs+=w*odd*sgs/(ut*ut);
        }
        auto& a=sums[idx];
        atomicAdd(&a.area,m.area);
        atomicAdd(&a.u,m.u); atomicAdd(&a.v,m.v); atomicAdd(&a.w,m.w);
        atomicAdd(&a.uu,m.uu); atomicAdd(&a.vv,m.vv); atomicAdd(&a.ww,m.ww);
        atomicAdd(&a.uv,m.uv);
        atomicAdd(&a.viscous,m.viscous);
        atomicAdd(&a.sgs,m.sgs);
    }
}
__global__ void normalize(int n,Moments* sums) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto& a=sums[i];
    double w=1/a.area;
    a.u*=w; a.v*=w; a.w*=w;
    a.uu*=w; a.vv*=w; a.ww*=w; a.uv*=w;
    a.viscous*=w; a.sgs*=w;
}
} // namespace channel_model
