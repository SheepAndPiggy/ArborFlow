#include "pressure.cuh"
#include <cooperative_groups.h>
#include <algorithm>

namespace arborflow {
namespace {
// A positive pressure mobility in the deep solid prevents new pressure null
// spaces as the interface crosses nodes. This only regularizes the projection.
constexpr double floorWeight=1e-4;
__global__ void weights(int size, const Boundary* boundary, Dual* w) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<size) w[k]=floorWeight+(1-floorWeight)*boundary[k].mu0;
}
// Element block of G^T W w G. A face basis contributes to both adjacent
// cells, including the lift into the exterior element.
__device__ void accumulate(Block& a, int axis, double z, double g0, double g1, double w) {
    double g[4]={g0,axis==0 ? g1 : z*g0,axis==0 ? z*g0 : g1,z*g1};
    for(int i=0;i<4;i++)
        for(int j=0;j<=i;j++) a.l[i][j]+=w*g[i]*g[j];
}
__global__ void factor(int count, const Cell* cells, const Dual* w, Block* factors) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=count) return;
    Block a{};
    for(int axis=0;axis<2;axis++) {
        for(int t=0;t<3;t++) {
            for(int i=0;i<3;i++) {
                double g0=-3.*(i-1), mass=weight(i)*weight(t);
                int k=faceNode(c,axis,i,t);
                accumulate(a,axis,t-1,g0,i==1 ? 2 : -1,mass*w[k].v);
                if(i==1) continue;
                int other=cells[c].neighbor[2*axis+i/2];
                int remote=faceNode(other,axis,2-i,t);
                accumulate(a,axis,t-1,g0,-3,mass*w[remote].v);
            }
        }
    }
    for(int i=0;i<4;i++) {
        for(int j=0;j<=i;j++) {
            double d=a.l[i][j];
            for(int k=0;k<j;k++) d-=a.l[i][k]*a.l[j][k];
            a.l[i][j]=i==j ? 1./sqrt(d) : d*a.l[j][j];
        }
    }
    factors[c]=a;
}
__device__ Modes precondition(const Block& a, Modes b) {
    double x[4]={b.c,b.x,b.y,b.xy};
    for(int i=0;i<4;i++) {
        for(int j=0;j<i;j++) x[i]-=a.l[i][j]*x[j];
        x[i]*=a.l[i][i];
    }
    for(int i=3;i>=0;i--) {
        for(int j=i+1;j<4;j++) x[i]-=a.l[j][i]*x[j];
        x[i]*=a.l[i][i];
    }
    return {x[0],x[1],x[2],x[3]};
}

// One warp per block. Each block repeats the same final reduction, so
// every lane takes exactly the same exit branch around grid.sync().
constexpr int lanes=32;
__device__ double warpSum(double x) {
    for(int j=16;j;j/=2) x+=__shfl_down_sync(0xffffffff,x,j);
    return __shfl_sync(0xffffffff,x,0);
}
__device__ double gridSum(double x, double* sums, cooperative_groups::grid_group grid) {
    double local=warpSum(x);
    if(threadIdx.x==0) sums[blockIdx.x]=local;
    grid.sync();
    double total=0;
    for(int i=threadIdx.x;i<gridDim.x;i+=lanes) total+=sums[i];
    return warpSum(total);
}
__global__ void extract(int size, const Velocity* u, Vector* work) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<size) work[k]={u[k].x.v,u[k].y.v};
}
struct System {
    int n;
    const Cell* cells;
    const Dual* mobility;
    const Block* factors;
    const Vector* rhs;
    Modes *q,*r,*p,*ap;
    double* partial;
    Convergence* status;
};

// Persistent matrix-free PCG. The two alternating reduction buffers prevent
// a fast block from overwriting sums still being read by another block.
__global__ void solve(System a, int limit, double tolerance) {
    auto grid=cooperative_groups::this_grid();
    int first=blockIdx.x*lanes+threadIdx.x, stride=gridDim.x*lanes;
    double rz=0;
    for(int c=first;c<a.n;c+=stride) {
        Modes rhs=transpose(a.cells[c],c,a.rhs);
        Modes z=precondition(a.factors[c],rhs);
        a.q[c]={};
        a.r[c]=rhs;
        a.p[c]=z;
        rz+=dot(rhs,z);
    }
    double rho=gridSum(rz,a.partial,grid);
    double target=fmax(tolerance*tolerance*rho,1e-30*a.n);
    int it=0;
    while(it<limit && rho>target && isfinite(rho)) {
        double pap=0;
        for(int c=first;c<a.n;c+=stride) {
            Modes v=schur(a.cells[c],c,a.p,a.mobility);
            a.ap[c]=v;
            pap+=dot(a.p[c],v);
        }
        double denom=gridSum(pap,a.partial+gridDim.x,grid);
        if(!(denom>0 && isfinite(denom))) break;
        double alpha=rho/denom;
        rz=0;
        for(int c=first;c<a.n;c+=stride) {
            a.q[c]=a.q[c]+a.p[c]*alpha;
            Modes v=a.r[c]-a.ap[c]*alpha;
            a.r[c]=v;
            Modes z=precondition(a.factors[c],v);
            a.ap[c]=z;
            rz+=dot(v,z);
        }
        double next=gridSum(rz,a.partial,grid);
        double beta=next/rho;
        rho=next;
        ++it;
        if(!(rho>target && isfinite(rho))) break;
        for(int c=first;c<a.n;c+=stride) a.p[c]=a.ap[c]+a.p[c]*beta;
        grid.sync();
    }
    if(first==0) {
        if(!isfinite(rho) || rho<0 || rho>target) ++a.status->failures;
        a.status->maxIterations=max(a.status->maxIterations,it);
    }
}
__global__ void fixGauge(int n, Modes* q) {
    double sum=0;
    for(int i=threadIdx.x;i<n;i+=threads) sum+=q[i].c;
    __shared__ double parts[threads/lanes];
    double total=warpSum(sum);
    if(threadIdx.x%lanes==0) parts[threadIdx.x/lanes]=total;
    __syncthreads();
    double mean=warpSum(threadIdx.x%lanes<threads/lanes ? parts[threadIdx.x%lanes] : 0.)/n;
    for(int i=threadIdx.x;i<n;i+=threads) q[i].c-=mean;
}
// Differentiate A q = B u*, A = B w G. The second RHS is B(du* - dw Gq).
__global__ void correct(int size, const Cell* cells, const Dual* w, const Modes* q,
                        bool derivative, Velocity* u, Vector* work) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=size) return;
    int c=k/9;
    auto g=gradient(cells[c],c,k%3,k/3%3,q);
    if(!derivative) {
        u[k].x=u[k].x-w[k]*g.x;
        u[k].y=u[k].y-w[k]*g.y;
        work[k]={u[k].x.d,u[k].y.d};
    } else {
        u[k].x.d-=w[k].v*g.x;
        u[k].y.d-=w[k].v*g.y;
    }
}
}
Projection::Projection(int n)
    : count_(n), mobility_(9*n), factors_(n), q_(n), dq_(n), r_(n), p_(n), ap_(n),
      work_(9*n), state_(1) {
    int device, sms, capacity, supported;
    gpu::check(cudaGetDevice(&device),"get device");
    gpu::check(cudaDeviceGetAttribute(&supported,cudaDevAttrCooperativeLaunch,device),"cooperative launch");
    if(!supported) throw std::runtime_error("pressure solver requires CUDA cooperative launch");
    gpu::check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device),"SM count");
    gpu::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&capacity,solve,lanes,0),"PCG occupancy");
    resident_=std::min((n+lanes-1)/lanes,sms*capacity);
    partial_.resizeDiscard(2*resident_);
    state_.fillBytes(0);
    dq_.fillBytes(0);
}
void Projection::prepare(const Cell* cells, const Boundary* boundary) {
    weights<<<blocks(9*count_),threads>>>(9*count_,boundary,mobility_.data());
    factor<<<blocks(count_),threads>>>(count_,cells,mobility_.data(),factors_.data());
    gpu::check(cudaGetLastError(),"pressure weights");
}
void Projection::project(const Cell* cells, Velocity* u, int limit, double tol, bool tangent) {
    int n=count_, nv=blocks(9*n);
    extract<<<nv,threads>>>(9*n,u,work_.data());
    for(int pass=0;pass<(tangent ? 2 : 1);pass++) {
        auto q=pass==0 ? q_.data() : dq_.data();
        System a{n,cells,mobility_.data(),factors_.data(),work_.data(),q,
                 r_.data(),p_.data(),ap_.data(),partial_.data(),state_.data()};
        void* args[]={&a,&limit,&tol};
        gpu::check(cudaLaunchCooperativeKernel(solve,resident_,lanes,args),"cooperative PCG");
        fixGauge<<<1,threads>>>(n,q);
        correct<<<nv,threads>>>(9*n,cells,mobility_.data(),q,pass!=0,u,work_.data());
    }
    gpu::check(cudaGetLastError(),"pressure projection");
}
} // namespace arborflow
