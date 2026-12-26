#include "pressure.cuh"

namespace diffibm {
namespace {
// A positive pressure mobility in the deep solid prevents new pressure null
// spaces as the interface crosses nodes. This only regularizes the projection.
constexpr double floorWeight=1e-4;
__global__ void weights(int size, const Boundary* boundary, Dual* w) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<size) w[k]=floorWeight+(1-floorWeight)*boundary[k].mu0;
}
__global__ void diagonal(int count, const Cell* cells, const Dual* w, Modes* inverse) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=count) return;
    auto d=transpose<true>(cells[c],c,nullptr,w);
    inverse[c]={1/d.c,1/d.x,1/d.y,1/d.xy};
}

// Two fixed-order reductions per PCG iteration. No host convergence polling.
__device__ double sumBlock(double x) {
    __shared__ double sums[threads/32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for(int j=16;j;j/=2) x+=__shfl_down_sync(0xffffffff,x,j);
    if(lane==0) sums[warp]=x;
    __syncthreads();
    x=threadIdx.x<threads/32 ? sums[lane] : 0;
    if(!warp) for(int j=16;j;j/=2) x+=__shfl_down_sync(0xffffffff,x,j);
    return x;
}
__device__ void partialDot(double value, double* partial) {
    double sum=sumBlock(value);
    if(!threadIdx.x) partial[blockIdx.x]=sum;
}
__global__ void extract(int size, const Velocity* u, Vector* work) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<size) work[k]={u[k].x.v,u[k].y.v};
}
__global__ void initialize(int n, const Cell* cells, const Vector* work, const Modes* inv,
                           Modes* q, Modes* r, Modes* p, double* partial) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    double rho=0;
    if(c<n) {
        Modes rhs=transpose(cells[c],c,work);
        q[c]={};
        r[c]=rhs;
        p[c]=product(inv[c],rhs);
        rho=dot(rhs,p[c]);
    }
    partialDot(rho,partial);
}
enum Operation { Start, Alpha, Beta };
__global__ void scalar(Operation op, int n, const double* partial,
                       Convergence* s, int count, double tol) {
    double value=0;
    for(int i=threadIdx.x;i<n;i+=threads) value+=partial[i];
    double sum=sumBlock(value);
    if(threadIdx.x) return;
    if(op!=Start && !s->active) return;
    if(!isfinite(sum) || sum<0 || (op==Alpha && sum==0)) {
        s->active=0;
        ++s->failures;
        return;
    }
    if(op==Alpha) {
        s->alpha=s->rho/sum;
        return;
    }
    if(op==Start) {
        s->iterations=0;
        s->target=fmax(tol*tol*sum,1e-30*count);
    } else {
        s->beta=sum/s->rho;
        ++s->iterations;
    }
    s->rho=sum;
    s->active=sum>s->target;
}
__global__ void applyGradient(int size, const Cell* cells, const Modes* p,
                              const Dual* w, Vector* work, const Convergence* s) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(!s->active || k>=size) return;
    int c=k/9;
    auto g=gradient(cells[c],c,k%3,k/3%3,p);
    work[k]={w[k].v*g.x,w[k].v*g.y};
}
__global__ void applyTranspose(int n, const Cell* cells, const Vector* work, const Modes* p,
                               Modes* ap, double* partial, const Convergence* s) {
    if(!s->active) return;
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    double sum=0;
    if(c<n) {
        ap[c]=transpose(cells[c],c,work);
        sum=dot(ap[c],p[c]);
    }
    partialDot(sum,partial);
}
__global__ void update(int n, const Modes* inv, Modes* q, Modes* r, const Modes* p,
                       const Modes* ap, double* partial, const Convergence* s) {
    if(!s->active) return;
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    double rho=0;
    if(c<n) {
        q[c]=q[c]+p[c]*s->alpha;
        Modes v=r[c]-ap[c]*s->alpha;
        r[c]=v;
        rho=dot(v,product(inv[c],v));
    }
    partialDot(rho,partial);
}
__global__ void direction(int n, const Modes* inv, const Modes* r, Modes* p,
                          const Convergence* s) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(s->active && c<n) p[c]=product(inv[c],r[c])+p[c]*s->beta;
}
__global__ void fixGauge(int n, Modes* q, Convergence* s) {
    double sum=0;
    for(int i=threadIdx.x;i<n;i+=threads) sum+=q[i].c;
    double total=sumBlock(sum);
    __shared__ double mean;
    if(!threadIdx.x) {
        if(s->active) ++s->failures;
        s->maxIterations=max(s->iterations,s->maxIterations);
        mean=total/n;
    }
    __syncthreads();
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
    : count_(n), mobility_(9*n), inverse_(n), q_(n), dq_(n), r_(n), p_(n), ap_(n),
      work_(9*n), partial_(blocks(n)), state_(1) {
    state_.fillBytes(0);
    dq_.fillBytes(0);
}
void Projection::prepare(const Cell* cells, const Boundary* boundary) {
    weights<<<blocks(9*count_),threads>>>(9*count_,boundary,mobility_.data());
    diagonal<<<blocks(count_),threads>>>(count_,cells,mobility_.data(),inverse_.data());
    gpu::check(cudaGetLastError(),"pressure weights");
}
void Projection::project(const Cell* cells, Velocity* u, int limit, double tol, bool tangent) {
    int n=count_, nb=blocks(n), nv=blocks(9*n);
    auto w=mobility_.data();
    auto inv=inverse_.data();
    auto r=r_.data(), p=p_.data(), ap=ap_.data();
    auto work=work_.data();
    auto partial=partial_.data();
    auto s=state_.data();
    extract<<<nv,threads>>>(9*n,u,work);
    for(int pass=0;pass<(tangent ? 2 : 1);pass++) {
        auto q=pass==0 ? q_.data() : dq_.data();
        initialize<<<nb,threads>>>(n,cells,work,inv,q,r,p,partial);
        scalar<<<1,threads>>>(Start,nb,partial,s,n,tol);
        for(int iter=0;iter<limit;iter++) {
            applyGradient<<<nv,threads>>>(9*n,cells,p,w,work,s);
            applyTranspose<<<nb,threads>>>(n,cells,work,p,ap,partial,s);
            scalar<<<1,threads>>>(Alpha,nb,partial,s,n,tol);
            update<<<nb,threads>>>(n,inv,q,r,p,ap,partial,s);
            scalar<<<1,threads>>>(Beta,nb,partial,s,n,tol);
            direction<<<nb,threads>>>(n,inv,r,p,s);
        }
        fixGauge<<<1,threads>>>(n,q,s);
        correct<<<nv,threads>>>(9*n,cells,w,q,pass!=0,u,work);
    }
    gpu::check(cudaGetLastError(),"pressure projection");
}
} // namespace diffibm
