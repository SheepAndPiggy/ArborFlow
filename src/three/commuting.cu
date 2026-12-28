#include "transfer.cuh"
#include "mixed.cuh"
#include "warp.cuh"
namespace arborflow::three {
namespace {
// In a coarse face coordinate x, L is a Q2 cardinal function on the
// whole interval (piece=-1) or on its left/right half, zero elsewhere.
// P is its L2 projection onto Q1 over the entire face coordinate.
// Split traces are evaluated from the child's side at shared endpoints.
// val = L, avg = (L+P L)/2, primitive = integral from 0 to x of L-P L.
struct Lift { double val,avg,primitive; };
__device__ Lift lift(int i,double x,int piece,int half) {
    double h=piece<0 ? 1. : .5;
    double lo=piece==1 ? .5 : 0.;
    double t=fmin(1.,fmax(0.,(x-lo)/h));
    double v=piece<0 || piece==half ? basis(i,t) : 0.;
    double m=h*weight(i), b=3.*(2.*lo+i*h-1.);
    double p=m*(1.+b*(2.*x-1.));
    double integral=i==0 ? t*(1.+t*(-1.5+t*(2./3))) :
                    i==1 ? t*t*(2.-t*(4./3)) : t*t*(-.5+t*(2./3));
    return {v,.5*(v+p),h*integral-m*x*(1.+b*(x-1.))};
}

// At each point form a piecewise H(div) field for the old leaf. Fix
// its face normal traces without changing the normal-line averages.
// The line average and both faces determine the axial quadratic. For f
// equal to its axial derivative, the two transverse lifts subtract
// (I-P_y)(I+P_z)f/2 + (I-P_z)(I+P_y)f/2 = (I-P_y P_z)f.
template<class T>
__device__ Vec<T> refine(Grid g,int c,const Vec<T>* u,const Cell& dst,int k) {
    auto cell=g.cells[c];
    auto x=(dst.node(k)-cell.lo)*(1./cell.h);
    auto mid=(dst.node(13)-cell.lo)*(1./cell.h);
    Vec<T> result{};
    for(int a=0;a<3;a++) {
        int y=tangential(a,0),z=tangential(a,1);
        double r=x[a];
        for(int s=0;s<3;s++) {
            const auto face=g.face(c,2*a+(s==2));
            int parts=s==1 ? 1 : face.count();
            T v=0,dy=0,dz=0;
            for(int q=0;q<parts;q++) {
                int nbr=face.neighbor[q];
                Lift b[3],d[3];
                for(int i=0;i<3;i++) {
                    b[i]=lift(i,x[y],parts==1 ? -1 : (q&1),mid[y]>.5);
                    d[i]=lift(i,x[z],parts==1 ? -1 : (q>>1),mid[z]>.5);
                }
                for(int j=0;j<3;j++) for(int i=0;i<3;i++) {
                    int t=node(a,0,i,j);
                    T val;
                    if(s==1) {
                        auto p=u+nodes*c+t;
                        val=(p[0][a]+4*p[stride(a)][a]+p[2*stride(a)][a])*(1./6);
                    } else if(parts==4) val=u[nodes*nbr+t+(2-s)*stride(a)][a];
                    else {
                        val=u[nodes*c+t+s*stride(a)][a];
                        if(face.piece<0) val=(val+u[nodes*nbr+t+(2-s)*stride(a)][a])*.5;
                    }
                    v=v+val*(b[i].val*d[j].val);
                    dy=dy+val*(b[i].primitive*d[j].avg);
                    dz=dz+val*(b[i].avg*d[j].primitive);
                }
            }
            double l=s==0 ? (1.-r)*(1.-3.*r) : s==1 ? 6.*r*(1.-r) : r*(3.*r-2.);
            double dl=s==0 ? 6.*r-4. : s==1 ? 6.-12.*r : 6.*r-2.;
            result[a]=result[a]+v*l;
            result[y]=result[y]-dy*dl;
            result[z]=result[z]-dz*dl;
        }
    }
    return result;
}

// Project the composite old normal flux onto a surviving or merged
// face. The preliminary volume L2 transfer need not match its trace.
template<class T>
__device__ Trace<T> restrictTrace(Grid old,Grid next,Sources src,const Vec<T>* u,const Vec<T>* raw,int c,int f) {
    int a=f/2,s=f%2;
    auto target=next.cells[c];
    int y=tangential(a,0),z=tangential(a,1);
    auto p=plane(raw,c,a,2*s);
    for(int m=0;m<4;m++) p.v[m]=-p.v[m];
    for(int j=src.begin;j<src.end;j++) {
        auto cell=old.cells[j];
        double r=cell.h/target.h;
        auto x=(cell.lo-target.lo)*(1./target.h);
        if(fabs(x[a]+s*r-s)>.25*r) continue;
        double b=rt3*(2*x[y]+r-1.),d=rt3*(2*x[z]+r-1.);
        auto t=normalTrace(old,u,j,a,s);
        p.v[0]=p.v[0]+r*r*t.v[0];
        p.v[1]=p.v[1]+r*r*(b*t.v[0]+r*t.v[1]);
        p.v[2]=p.v[2]+r*r*(d*t.v[0]+r*t.v[2]);
        p.v[3]=p.v[3]+r*r*(b*d*t.v[0]+r*(d*t.v[1]+b*t.v[2])+r*r*t.v[3]);
    }
    return p;
}

template<class T>
__global__ void fix(Grid old,Grid next,const Sources* map,const Vec<T>* u,Vec<T>* raw,Vec<T>* trial) {
    int c=warpCell(),k=cellLane();
    if(c>=next.count || k>=nodes) return;
    auto region=map[c];
    int r=region.begin,l=nodes*c+k;
    Vec<T> change{};
    if(next.levels[c]>old.levels[r]) {
        change=refine(old,r,u,next.cells[c],k)-raw[l];
    } else {
        // On the coarse side normalTrace already uses the fine leaves.
        // Modify both matching sides, including retained neighbours.
        bool same=next.levels[c]==old.levels[r];
        Trace<T> p{};
        bool changed=k<6 && next.face(c,k).piece!=4 && (!same || next.face(c,k).piece!=old.face(r,k).piece);
        if(!__any_sync(nodeMask,changed)) return;
        if(changed) p=restrictTrace(old,next,region,u,raw,c,k);
        __syncwarp(nodeMask);
        for(int f=0;f<6;f++) {
            int a=f/2,side=f%2,i=coordinate(k,a);
            Trace<T> z;
            for(int m=0;m<4;m++) z.v[m]=exchange(p.v[m],f);
            // With GLL weights 1:4:1, compensate each endpoint at the
            // midpoint so the line mean and total momentum do not change.
            double w=i==1 ? -.25 : i==side*2 ? 1. : 0.;
            change[a]=change[a]+w*z.eval(coordinate(k,tangential(a,0))-1,coordinate(k,tangential(a,1))-1);
        }
    }
    raw[l]=raw[l]+change;
    if(trial) trial[l]=trial[l]+change;
}
}
template<class T>
void matchDivergence(Grid old,Grid next,const Sources* map,const Vec<T>* u,Vec<T>* raw,Vec<T>* trial) {
    fix<<<cellBlocks(next.count),threads>>>(old,next,map,u,raw,trial);
    gpu::check(cudaGetLastError(),"commuting velocity transfer");
}
template void matchDivergence(Grid,Grid,const Sources*,const Point*,Point*,Point*);
template void matchDivergence(Grid,Grid,const Sources*,const Tangent*,Tangent*,Tangent*);
} // namespace arborflow::three
