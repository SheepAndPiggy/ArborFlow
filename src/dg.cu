#include "dg.cuh"

namespace arborflow {
namespace {
// Derivative of Lagrange basis j at node i on [0,1].
__device__ double D(int i, int j) {
    constexpr double d[3][3]={{-3,4,-1},{-1,0,1},{1,-4,3}};
    return d[i][j];
}
__device__ Dual component(Velocity u, int axis) { return axis==0 ? u.x : u.y; }

// RT1 = Q(2,1) x Q(1,2). Project each normal component onto P1
// tangentially, imposing the central numerical normal trace on both faces.
// The middle normal node preserves both interior moments (1 and tangent).
__device__ Dual linearTrace(const Velocity* u, int c, int axis, int l, int t) {
    Dual left=component(u[faceNode(c,axis,l,0)],axis);
    Dual mid=component(u[faceNode(c,axis,l,1)],axis);
    Dual right=component(u[faceNode(c,axis,l,2)],axis);
    return (left+4*mid+right)/6+(right-left)*(0.5*(t-1));
}
__device__ Dual normalFlux(const Cell& cell, int c, const Velocity* u, int axis, int i, int t) {
    int left=cell.neighbor[2*axis], right=cell.neighbor[2*axis+1];
    Dual lo=linearTrace(u,c,axis,0,t), hi=linearTrace(u,c,axis,2,t);
    Dual a=0.5*(lo+linearTrace(u,left,axis,2,t));
    Dual b=0.5*(hi+linearTrace(u,right,axis,0,t));
    if(i==0) return a;
    if(i==2) return b;
    return linearTrace(u,c,axis,1,t)+0.25*((lo-a)+(hi-b));
}
__global__ void reconstructFlux(const Cell* cells, int size, const Velocity* u, Velocity* flux) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=size) return;
    int c=k/9, i=k%3, j=k/3%3;
    flux[k]={normalFlux(cells[c],c,u,0,i,j),normalFlux(cells[c],c,u,1,j,i)};
}

// Strong DGSEM on a single coordinate line. Both traces use the same
// Rusanov speed, a smooth upper bound for 2 max(|u_n^-|,|u_n^+|).
__device__ Velocity line(const Cell& cell, int c, int axis, int i, int t,
                         const Velocity* field, const Velocity* flux, Dual nu) {
    Velocity u[3];
    Velocity convection{}, laplace{};
    for(int j=0;j<3;j++) {
        u[j]=field[faceNode(c,axis,j,t)];
        convection=convection-u[j]*(component(flux[faceNode(c,axis,j,t)],axis)*D(i,j));
        laplace=laplace+u[j]*(j==1 ? -8. : 4.);
    }
    for(int side=0;side<2;side++) {
        int f=2*side, other=cell.neighbor[2*axis+side];
        double sign=2*side-1;
        Velocity inside=u[f], outside=field[faceNode(other,axis,2-f,t)];
        Velocity jump=inside-outside;
        // SIPG adjoint consistency term lifts onto all three test functions.
        laplace=laplace+jump*(0.5*sign*D(f,i)/weight(i));
        if(i!=f) continue;
        Dual a=component(flux[faceNode(c,axis,f,t)],axis);
        Dual b=component(flux[faceNode(other,axis,2-f,t)],axis);
        Dual speed=2*root(a*a+b*b+1e-20);
        convection=convection+((inside*a-outside*b)*sign-jump*speed)*(0.5/weight(i));
        Dual normalJump=component(jump,axis)*root(0.5*(norm2(inside)+norm2(outside))+1e-20);
        if(axis==0) convection.x=convection.x-normalJump*(0.25/weight(i));
        else convection.y=convection.y-normalJump*(0.25/weight(i));
        Velocity diff{};
        for(int j=0;j<3;j++)
            diff=diff+field[faceNode(other,axis,j,t)]*D(2-f,j)-u[j]*D(f,j);
        laplace=laplace+(diff*(0.5*sign)-jump*9.)*(1./weight(i));
    }
    return (convection+laplace*(nu/cell.h))*(1./cell.h);
}
// Explicit grad-div penalty, tau_D = 0.25 |u| h/(p+1). Apply the
// mass-adjoint derivative to the weighted, dimensionless divergence.
__device__ Dual scaledDivergence(const Velocity* u, int i, int j) {
    Dual div=0;
    for(int t=0;t<3;t++)
        div=div+D(i,t)*u[3*j+t].x+D(j,t)*u[3*t+i].y;
    return div*root(norm2(u[3*j+i])+1e-20);
}
__device__ Velocity penalty(const Velocity* u, int i, int j, double h) {
    Velocity result{};
    for(int t=0;t<3;t++) {
        result.x=result.x+scaledDivergence(u,t,j)*(D(t,i)*weight(t)/weight(i));
        result.y=result.y+scaledDivergence(u,i,t)*(D(t,j)*weight(t)/weight(j));
    }
    return result*(0.25/(3*h));
}
__global__ void advanceFree(const Cell* cells, int size, const Velocity* old,
                            const Velocity* stage, const Velocity* flux, Dual nu, double dt, Velocity* result) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=size) return;
    int c=k/9, i=k%3, j=k/3%3;
    auto x=line(cells[c],c,0,i,j,stage,flux,nu);
    auto y=line(cells[c],c,1,j,i,stage,flux,nu);
    result[k]=old[k]+(x+y-penalty(stage+9*c,i,j,cells[c].h))*dt;
}

// Centered difference at +/- h/2. Average both DG traces at a coincident face.
__device__ Velocity centered(const Cell& cell, int c, int axis, int i, int t,
                             const Velocity* field) {
    int left=cell.neighbor[2*axis], right=cell.neighbor[2*axis+1];
    if(i==1) {
        auto hi=field[faceNode(c,axis,2,t)]+field[faceNode(right,axis,0,t)];
        auto lo=field[faceNode(c,axis,0,t)]+field[faceNode(left,axis,2,t)];
        return (hi-lo)*(0.5/cell.h);
    }
    auto plus=field[faceNode(i==0 ? c : right,axis,1,t)];
    auto minus=field[faceNode(i==0 ? left : c,axis,1,t)];
    return (plus-minus)*(1./cell.h);
}

__global__ void blend(const Cell* cells, int size, const Boundary* boundary,
                      const Velocity* freeFlow, Velocity* result) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=size) return;
    auto b=boundary[k];
    if(b.mu0.v==1 && b.mu0.d==0) { result[k]=freeFlow[k]; return; }
    if(b.mu0.v==0 && b.mu0.d==0) { result[k]=b.wall; return; }
    int c=k/9, i=k%3, j=k/3%3;
    auto dx=centered(cells[c],c,0,i,j,freeFlow);
    auto dy=centered(cells[c],c,1,j,i,freeFlow);
    auto dn=dx*b.normal.x+dy*b.normal.y-b.wallNormalDerivative;
    result[k]=b.wall+(freeFlow[k]-b.wall)*b.mu0+dn*b.mu1;
}
}
void massFlux(const Cell* cells, int count, const Velocity* projected, Velocity* flux) {
    reconstructFlux<<<blocks(9*count),threads>>>(cells,9*count,projected,flux);
    gpu::check(cudaGetLastError(),"RT1 mass flux");
}
void predict(const Cell* cells, int count, const Velocity* old, const Velocity* stage,
             const Velocity* flux, Dual viscosity, double dt, Velocity* freeFlow) {
    advanceFree<<<blocks(9*count),threads>>>(cells,9*count,old,stage,flux,viscosity,dt,freeFlow);
    gpu::check(cudaGetLastError(),"DG predictor");
}
void immerse(const Cell* cells, int count, const Boundary* boundary,
             const Velocity* freeFlow, Velocity* immersed) {
    blend<<<blocks(9*count),threads>>>(cells,9*count,boundary,freeFlow,immersed);
    gpu::check(cudaGetLastError(),"BDIM blend");
}
} // namespace arborflow
