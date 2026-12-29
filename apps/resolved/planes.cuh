#pragma once
#include "statistics.cuh"

namespace channel_stats {

// Negative bins record the wall slope and extra subcell samples.
// Nonnegative bins match the GLL heights in the standard history.
constexpr int extraPlanes=6;
struct Moments {
    double y,u,v,w,uu,vv,ww,uv,p,mv,sy,load,fy,area;
    __device__ Moments operator+(const Moments& b) const {
        return {y+b.y,u+b.u,v+b.v,w+b.w,uu+b.uu,vv+b.vv,ww+b.ww,uv+b.uv,p+b.p,
                mv+b.mv,sy+b.sy,load+b.load,fy+b.fy,area+b.area};
    }
};

// Three Gauss points exactly integrate products of Q2 velocity traces
// on each horizontal element. Evaluate the velocity before squaring.
__global__ void sampleMoments(Mesh m,const Point* u,const Point* flux,const Stress<double>* stress,
                              const Pressure* q,double re,double dt,const Point* impulse,int steps,
                              Moments* rows) {
    using Sum=cub::BlockReduce<Moments,threads>;
    __shared__ typename Sum::TempStorage tmp;
    int b=blockIdx.x,bin=b-extraPlanes;
    auto l=m.layout;
    int n=l.fineLayers()+l.core;
    bool extra=bin<0,slope=b==0;
    int traces=(bin>0 && bin<2*n && !(bin%2))?2:1;
    Moments local{};
    for(int top=0;top<2;top++)for(int t=0;t<traces;t++) {
        int depth=extra?0:bin/2-(t || bin==2*n);
        const auto& cell=m.layers[layerId(l,top,depth)];
        constexpr double fractions[extraPlanes]={0.,1./32,1./16,1./8,1./4,3./4};
        double s=extra?fractions[b]:.5*(bin-2*depth);
        double sign=top?-1.:1.,ref=top?1.-s:s;
        for(int i=threadIdx.x;i<9*cell.nx*cell.nz;i+=blockDim.x) {
            int a=i%3,c=i/3%3,e=cell.first+i/9;
            double x=.5+.3872983346207417*(a-1),z=.5+.3872983346207417*(c-1);
            double w=(a==1?8.:5.)*(c==1?8.:5.)/324./(cell.nx*cell.nz*2*traces);
            Point v{};
            for(int k=0;k<9;k++) {
                Point line{};
                if(extra && l.cubicNormal && !slope) {
                    Point values[3];
                    for(int j=0;j<3;j++)values[j]=u[e*nodes+node(1,j,k%3,k/3)];
                    line=WallNormalLine{2*top}.evaluate(values,Point{0.,1.,0.},ref,0.);
                } else if(extra) {
                    for(int j=0;j<3;j++) {
                        double d=slope ? sign*deriv(top*2,j)*cell.inv.y/re : basis(j,ref);
                        auto value=u[e*nodes+node(1,j,k%3,k/3)];
                        auto term=value*d;
                        if(l.cubicNormal && slope)
                            term.y=value.y*sign*WallNormalLine{2*top}.derivative(2*top,j)*cell.inv.y/re;
                        line=line+term;
                    }
                } else line=u[e*nodes+node(1,int(ref*2),k%3,k/3)];
                v=v+line*(basis(k%3,x)*basis(k/3,z));
            }
            v.y*=sign;
            double y=top?2.-cell.lo-ref*cell.h.y:cell.lo+ref*cell.h.y;
            local=local+Moments{w*y,w*v.x,w*v.y,w*v.z,w*v.x*v.x,w*v.y*v.y,w*v.z*v.z,
                                w*v.x*v.y,0.,0.,0.,0.,0.,w};
            if(extra)continue;
            // Horizontal average kills the other six pressure modes.
            // v times RT1 normal transport is at most cubic in x and z.
            double g=weight(a)*weight(c)/(cell.nx*cell.nz*2*traces);
            int k=e*nodes+node(1,int(ref*2),a,c);
            local.p+=w*((q[e].v[0]+rt3*(2.*ref-1)*q[e].v[2])*1.5/dt);
            local.mv+=g*flux[k].y*u[k].y;
            local.sy+=g*stress[k].tau.yy;
            if(bin==0) {
                auto force=impulse[top*l.wallNodes()/2+i]*(1./(steps*dt));
                local.load+=g*force.x;
                local.fy+=g*force.y;
            }
        }
    }
    auto r=Sum(tmp).Sum(local);
    if(!threadIdx.x)rows[b]=rows[b]+r;
}

__global__ void meanMoments(Moments* rows,int n,int samples) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    auto& a=rows[i];
    a.y/=samples;a.u/=samples;a.v/=samples;a.w/=samples;
    a.uu/=samples;a.vv/=samples;a.ww/=samples;a.uv/=samples;
    a.p/=samples;a.mv/=samples;a.sy/=samples;
    a.load/=samples;a.fy/=samples;a.area/=samples;
}
} // namespace channel_stats
