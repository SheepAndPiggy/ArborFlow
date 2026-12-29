#include "projection.cuh"
#include <cooperative_groups.h>
#include <algorithm>

namespace arborflow::three::sharp {
namespace {
namespace cg=cooperative_groups;

template<class T> struct System {
    Coupling<T> op;
    NormalBlocks matrix;
    const double* inverse;
    double *x,*r,*p,*z,*input,*output;
    double2* partial;
    Iteration* info;
    double* auxiliary;
    int degree;
};

// P extracts/injects the first coefficient of each pressure block.
// The recovery of pure quadratic terms has no constant column, so
// A0 = P^T A P is exactly the (0,0) entry of each cached block.
__global__ void extractConstants(int n,int width,NormalBlocks a,double* aux) {
    int c=(blockIdx.x*threads+threadIdx.x)/32,k=threadIdx.x%32;
    if(c>=n)return;
    double d=0.;
    for(int j=a.offsets[c]+k;j<a.offsets[c+1];j+=32) {
        double v=a.values[std::size_t(j)*width*width];
        aux[3*n+j]=v;
        d+=fabs(v);
    }
    for(int i=16;i;i/=2)d+=__shfl_down_sync(0xffffffff,d,i);
    if(!k)aux[c]=d>0.?1./d:0.;
}

// Fourth-kind Chebyshev iteration starting at zero (Lottes 2022,
// arXiv:2202.08830). Scaling by the
// absolute row sum bounds the spectrum of D^-1 A0 by [0,1]. Fixed
// coefficients keep this additive subspace correction linear for PCG.
template<bool initial,class T>
__device__ double constants(cg::grid_group grid,const System<T>& s,int n) {
    auto inverse=s.auxiliary,x=inverse+n,old=x+n,values=old+n;
    int i=blockIdx.x*threads+threadIdx.x,stride=gridDim.x*threads,l=threadIdx.x%32;
    if(!initial)grid.sync();
    for(int c=i;c<n;c+=stride) {
        old[c]=0.;
        x[c]=(4./3.)*inverse[c]*s.r[np*c];
    }
    grid.sync();
    auto m=s.matrix;
    for(int j=1;j<s.degree;j++) {
        for(int c=i/32;c<n;c+=stride/32) {
            double v=0.;
            for(int k=m.offsets[c]+l;k<m.offsets[c+1];k+=32)
                v+=values[k]*x[m.columns[k]];
            for(int k=16;k;k/=2)v+=__shfl_down_sync(0xffffffff,v,k);
            if(!l)old[c]=x[c]+(2.*j-1.)/(2.*j+3.)*(x[c]-old[c])
                        +(8.*j+4.)/(2.*j+3.)*inverse[c]*(s.r[np*c]-v);
        }
        grid.sync();
        auto swap=old;old=x;x=swap;
    }
    double rho=0.;
    for(int c=i;c<n;c+=stride) {
        s.z[c*np]+=x[c];
        if(initial)s.p[c*np]=s.z[c*np];
        rho+=x[c]*s.r[c*np];
    }
    return rho;
}

__device__ double2 blockSum(double2 v) {
    __shared__ double2 sums[threads/32];
    int k=threadIdx.x;
    for(int j=16;j;j/=2) {
        v.x+=__shfl_down_sync(0xffffffff,v.x,j);
        v.y+=__shfl_down_sync(0xffffffff,v.y,j);
    }
    if(!(k%32))sums[k/32]=v;
    __syncthreads();
    if(!k) {
        for(int j=1;j<threads/32;j++) {v.x+=sums[j].x;v.y+=sums[j].y;}
        sums[0]=v;
    }
    __syncthreads();
    v=sums[0];
    __syncthreads();
    return v;
}

// All CTAs reduce the same small array in the same order. Alternate
// arrays for the two reductions so peers cannot overwrite unconsumed
// data before the next grid barrier.
__device__ double2 globalSum(cg::grid_group grid,double2 v,double2* partial) {
    auto sum=blockSum(v);
    if(!threadIdx.x)partial[blockIdx.x]=sum;
    grid.sync();
    double2 total{};
    for(int i=threadIdx.x;i<gridDim.x;i+=threads) {
        total.x+=partial[i].x;
        total.y+=partial[i].y;
    }
    return blockSum(total);
}

template<int N>
__device__ double applyRows(NormalBlocks m,int n,const double* x,double* y) {
    int k=threadIdx.x;
    __shared__ double sum[threads];
    double dotProduct=0.;
    for(int c=blockIdx.x;c<n;c+=gridDim.x) {
        double a=0.;
        constexpr int width=N*N;
        if(k<(threads/width)*width)
            for(int j=m.offsets[c]+k/width;j<m.offsets[c+1];j+=threads/width)
                a+=m.values[std::size_t(j)*width+k%width]*x[m.columns[j]*N+k%width/N];
        sum[k]=a;
        __syncthreads();
        if(k<N) {
            for(int j=N;j<(threads/width)*width;j+=N)a+=sum[j+k];
            y[c*N+k]=a;
            dotProduct+=a*x[c*N+k];
        }
        __syncthreads();
    }
    return dotProduct;
}

template<class T>
__device__ void expand(const System<T>& s,int i,unsigned mask) {
    int c=i/np,k=i%np;
    Point a{};
    for(int r=s.op.start[c];r<s.op.start[c+1];r++)
        a=a+value(s.op.recovery[r].w[k])*s.p[s.op.link[r].peer*np+k];
    s.input[c*extended+k]=s.p[i];
    for(int d=np/2;d;d/=2) {
        a.x+=__shfl_down_sync(mask,a.x,d,np);
        a.y+=__shfl_down_sync(mask,a.y,d,np);
        a.z+=__shfl_down_sync(mask,a.z,d,np);
    }
    if(!k)for(int d=0;d<3;d++)s.input[c*extended+np+d]=a[d];
}

template<class T>
__device__ double restrictRow(const System<T>& s,int i) {
    int c=i/np,k=i%np;
    double x=s.output[c*extended+k];
    if(k)for(int r=s.op.start[c];r<s.op.start[c+1];r++) {
        auto link=s.op.link[r];
        auto b=s.output+link.peer*extended+np;
        x+=dot(value(s.op.recovery[link.reverse].w[k]),Point{b[0],b[1],b[2]});
    }
    return x;
}

// One eight-lane tile per Jacobi block. The upper triangle of inverse
// is not initialized, so read only the lower Cholesky inverse.
__device__ double2 jacobi(int k,unsigned mask,const double* R,double r) {
    double a=0.,b=0.;
    #pragma unroll
    for(int j=0;j<np;j++) {
        double v=__shfl_sync(mask,r,j,np);
        if(j<=k)a+=R[k*np+j]*v;
    }
    #pragma unroll
    for(int j=0;j<np;j++) {
        double v=__shfl_sync(mask,a,j,np);
        if(j>=k)b+=R[j*np+k]*v;
    }
    return {a,b};
}

template<int N,class T>
__global__ void solve(const __grid_constant__ System<T> s,double rtol,double atol,int limit) {
    auto grid=cg::this_grid();
    int i0=blockIdx.x*threads+threadIdx.x,stride=gridDim.x*threads;
    int n=s.op.space.domain.count;
    unsigned mask=0xffu<<(threadIdx.x&24);
    Iteration state=*s.info;
    if(state.status)return;
    double tolerance=fmax(atol,rtol*state.initial);
    if(s.degree) {
        auto rho=constants<true>(grid,s,n);
        state.rho+=globalSum(grid,{rho,0.},s.partial+gridDim.x).x;
    }
    for(int step=0;step<limit && !state.status;step++) {
        if constexpr(N==extended) {
            for(int i=i0;i<n*np;i+=stride)expand(s,i,mask);
            grid.sync();
        }
        // p^T A p = (E p)^T (K^T K) (E p). The transpose is only
        // needed in the vector update and shares its memory traffic.
        double norm=applyRows<N>(s.matrix,n,s.input,s.output);
        double sigma=globalSum(grid,{norm,0.},s.partial).x;
        if(!(sigma>0. && isfinite(sigma))) {state.status=-5;break;}
        state.alpha=state.rho/sigma;
        double2 dotPair{};
        for(int i=i0;i<n*np;i+=stride) {
            int c=i/np;
            double ap=N==extended ? restrictRow(s,i):s.output[i];
            s.x[i]+=state.alpha*s.p[i];
            double r=s.r[i]-state.alpha*ap;
            s.r[i]=r;
            auto w=jacobi(i%np,mask,s.inverse+np*np*c,r);
            s.z[i]=w.y;
            dotPair.x+=w.x*w.x;
            dotPair.y+=r*r/value(s.op.space.domain.groups[c].volume);
        }
        if(s.degree)dotPair.x+=constants<false>(grid,s,n);
        auto norms=globalSum(grid,dotPair,s.partial+gridDim.x);
        ++state.steps;
        state.remaining=sqrt(norms.y);
        if(!isfinite(norms.x+norms.y))state.status=-3;
        else if(state.remaining<=tolerance)state.status=1;
        else if(!(norms.x>0.))state.status=-4;
        if(state.status)break;
        state.beta=norms.x/state.rho;
        state.rho=norms.x;
        for(int i=i0;i<n*np;i+=stride)s.p[i]=s.z[i]+state.beta*s.p[i];
        grid.sync();
    }
    if(!i0)*s.info=state;
}

template<int N,class T>
int capacity(int device,int cells) {
    int count=0,blocks=0;
    gpu::check(cudaDeviceGetAttribute(&count,cudaDevAttrMultiProcessorCount,device),"pressure SM count");
    gpu::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,solve<N,T>,threads,0),"PCG occupancy");
    // Keep the two scalar reductions small. Larger sparse matrices
    // benefit from more outstanding reads, small grids pay at each sync.
    int waves=cells<=2*count ? 1 : cells<=16*count ? 2:4;
    return std::min(512,count*std::min(blocks,waves));
}
}

template<class T>
void Projection<T>::configureGrid() {
    int device=0,coop=0;
    gpu::check(cudaGetDevice(&device),"pressure device");
    gpu::check(cudaDeviceGetAttribute(&coop,cudaDevAttrCooperativeLaunch,device),"cooperative projection support");
    int n=op_.space.domain.count;
    int maximum=coop?(op_.square?capacity<extended,T>(device,n):capacity<np,T>(device,n)):0;
    grid_=std::min(maximum,n);
    // Synchronizing the extra sweeps costs more than it saves for tiny
    // systems. Q1 without recovery is also cheaper at the fine level.
    coarseSteps_=!grid_ || n<(op_.square?128:512) ? 0 : n<384 ? 4 : n<4096 ? 8:16;
    auxiliary_.resizeDiscard(coarseSteps_?matrix_.blockCount()+3ull*n:0);
    if(coarseSteps_) {
        extractConstants<<<blocks(n*32),threads>>>(n,op_.width(),matrix_.view(),auxiliary_.data());
        gpu::check(cudaGetLastError(),"extract constant pressure subspace");
    }
}

template<class T>
void Projection<T>::iterate(double rtol,double atol,int limit) {
    System<T> sys{op_,matrix_.view(),inverse_.data(),x_.data(),r_.data(),p_.data(),z_.data(),
                  op_.square?expanded_.data():p_.data(),op_.square?product_.data():ap_.data(),
                  partial_.data(),iteration_.data(),auxiliary_.data(),coarseSteps_};
    auto kernel=op_.square?solve<extended,T>:solve<np,T>;
    void* args[]={&sys,&rtol,&atol,&limit};
    gpu::check(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel),grid_,threads,args),
               "launch cooperative pressure iteration");
}

template void Projection<double>::configureGrid();
template void Projection<Dual>::configureGrid();
template void Projection<double>::iterate(double,double,int);
template void Projection<Dual>::iterate(double,double,int);
} // namespace arborflow::three::sharp
