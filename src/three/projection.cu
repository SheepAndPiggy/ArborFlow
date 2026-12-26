#include "projection.cuh"
#include <cooperative_groups.h>
#include <cmath>
#include <algorithm>
#include <type_traits>

namespace diffibm::three {
namespace {
constexpr int lanes=32;
__device__ double warpSum(double x) {
    for(int i=16;i;i/=2) x+=__shfl_down_sync(0xffffffff,x,i);
    return __shfl_sync(0xffffffff,x,0);
}
__device__ double blockSum(double x) {
    __shared__ double parts[threads/lanes];
    int lane=threadIdx.x%lanes;
    x=warpSum(x);
    if(!lane) parts[threadIdx.x/lanes]=x;
    __syncthreads();
    x=warpSum(lane<threads/lanes ? parts[lane] : 0.);
    __syncthreads();
    return x;
}
__device__ double gridSum(double x,double* partial,cooperative_groups::grid_group grid) {
    double total=blockSum(x);
    if(threadIdx.x==0) partial[blockIdx.x]=total;
    grid.sync();
    x=0;
    for(int i=threadIdx.x;i<gridDim.x;i+=threads) x+=partial[i];
    return blockSum(x);
}
__device__ double precondition(const Block& inverse,double x,int i) {
    double y=0;
    for(int j=0;j<8;j++) y+=inverse.col[j][i]*__shfl_sync(0xffu<<(threadIdx.x%32/8*8),x,j,8);
    return y;
}

struct Workspace {
    Pressure *r,*p,*ap,*solution;
    double* sums;
    SolveStats* stats;
    bool warm;
};

__device__ double extend(const Multilevel& m, int c, int corner) {
    const auto& patch=m.nodes[c];
    int id=patch.vertex[corner];
    double z=id>=0 ? m.correction[id] : 0;
    if(patch.parent>=0) {
        const auto& p=m.prolonged[patch.parent];
        for(int j=0;j<8;j++) z+=parentBasis(j,patch.octant,corner)*p.v[j];
    }
    return z;
}

// Add the continuous-space correction sum_l P_l D_l^-1 P_l^T r.
// All eight lanes of a cell traverse the hierarchy together.
__device__ void bpx(Matrix a,Workspace b,Multilevel m,double strength,
                    cooperative_groups::grid_group grid) {
    int lane=threadIdx.x%8;
    int first=blockIdx.x*(threads/8)+threadIdx.x/8, stride=gridDim.x*(threads/8);
    int n=a.grid.count;
    unsigned mask=0xffu<<(threadIdx.x%32/8*8);
    for(int c=first;c<n;c+=stride) {
        double x=b.r[c].v[lane], result=0;
        for(int j=0;j<8;j++) result+=vertexBasis(lane,j)*__shfl_sync(mask,x,j,8);
        m.restricted[c].v[lane]=result;
    }
    grid.sync();
    int depth=m.levels->levels;
    for(int d=depth-1;d>=0;d--) {
        for(int c=m.levels->begin[d]+first;c<m.levels->end[d];c+=stride) {
            double result=0;
            for(int q=0;q<8;q++) {
                const auto& p=m.restricted[m.nodes[c].child[q]];
                for(int j=0;j<8;j++) result+=parentBasis(lane,q,j)*p.v[j];
            }
            m.restricted[c].v[lane]=result;
        }
        grid.sync();
    }
    for(int c=first;c<m.levels->count;c+=stride) {
        double x=0;
        int k=m.nodes[c].incident[lane];
        if(k>=0) x=m.restricted[k].v[lane];
        for(int j=4;j;j/=2) x+=__shfl_down_sync(mask,x,j,8);
        if(!lane) m.correction[c]=strength*m.scale[c]*x;
    }
    grid.sync();
    for(int d=0;d<depth;d++) {
        for(int c=m.levels->begin[d]+first;c<m.levels->end[d];c+=stride)
            m.prolonged[c].v[lane]=extend(m,c,lane);
        grid.sync();
    }
    for(int c=first;c<n;c+=stride) {
        double x=extend(m,c,lane),result=0;
        for(int j=0;j<8;j++) result+=vertexBasis(j,lane)*__shfl_sync(mask,x,j,8);
        b.ap[c].v[lane]+=result;
    }
}
struct Norms { double rho,weak; };
// The convergence norm is independent of the preconditioner. With the
// normalized modal basis this is the squared physical L2 weak divergence.
__device__ Norms preconditioned(Matrix a, Workspace b, Multilevel m,double strength,
                               cooperative_groups::grid_group grid) {
    int i=threadIdx.x%8;
    int first=blockIdx.x*(threads/8)+threadIdx.x/8, stride=gridDim.x*(threads/8);
    Norms t{};
    for(int c=first;c<a.grid.count;c+=stride) {
        double r=b.r[c].v[i], h=a.grid.cells[c].h;
        const auto& st=a.layout[c];
        b.ap[c].v[i]=st.first<0 ? r/simpleDiagonal(st,i) : precondition(a.data[st.first+1],r,i);
        t.weak+=r*r/(h*h*h);
    }
    if(strength>0) bpx(a,b,m,strength,grid);
    for(int c=first;c<a.grid.count;c+=stride)
        t.rho+=b.r[c].v[i]*b.ap[c].v[i];
    return t;
}
__device__ Norms reduceNorms(Norms t,double* sums,cooperative_groups::grid_group grid) {
    double rho=blockSum(t.rho), weak=blockSum(t.weak);
    if(!threadIdx.x) {
        sums[blockIdx.x]=rho;
        sums[blockIdx.x+gridDim.x]=weak;
    }
    grid.sync();
    Norms total{};
    for(int i=threadIdx.x;i<gridDim.x;i+=threads) {
        total.rho+=sums[i];
        total.weak+=sums[i+gridDim.x];
    }
    return {blockSum(total.rho),blockSum(total.weak)};
}
// Each group of eight lanes owns a leaf. Inactive final groups still
// participate in both global reductions and every grid synchronization.
__global__ void pcg(Matrix a,Workspace b,PressureOptions options,Multilevel m) {
    auto grid=cooperative_groups::this_grid();
    int i=threadIdx.x%8;
    int first=blockIdx.x*(threads/8)+threadIdx.x/8, stride=gridDim.x*(threads/8);
    int n=a.grid.count;
    bool reuse=false;
    double rhsNorm=0;
    if(b.warm) {
        // Accept a guess only when it reduces the unpreconditioned
        // divergence norm. Use the original RHS, not the smaller starting
        // residual, for the stopping criterion.
        Norms test{};
        for(int c=first;c<n;c+=stride) {
            double h=a.grid.cells[c].h;
            double rhs=b.r[c].v[i], e=rhs-b.ap[c].v[i];
            test.rho+=rhs*rhs/(h*h*h);
            test.weak+=e*e/(h*h*h);
        }
        auto both=reduceNorms(test,b.sums,grid);
        grid.sync();
        rhsNorm=both.rho;
        reuse=both.weak<rhsNorm;
        if(reuse) for(int c=first;c<n;c+=stride) b.r[c].v[i]-=b.ap[c].v[i];
    }
    auto local=preconditioned(a,b,m,options.multilevel,grid);
    for(int c=first;c<n;c+=stride) {
        b.p[c].v[i]=b.ap[c].v[i];
        if(!reuse) b.solution[c].v[i]=0;
    }
    auto norm=reduceNorms(local,b.sums,grid);
    if(!reuse) rhsNorm=norm.weak;
    double target=fmax(options.tolerance*options.tolerance*rhsNorm,1e-24);
    int it=0;
    while(it<options.maxIterations && norm.weak>target && norm.rho>0 && isfinite(norm.rho)) {
        double pap=0;
        for(int c=first;c<n;c+=stride) {
            double t=applyRow(a,b.p,c,i);
            b.ap[c].v[i]=t;
            pap+=t*b.p[c].v[i];
        }
        double denom=gridSum(pap,b.sums+2*gridDim.x,grid);
        if(!(denom>0 && isfinite(denom))) break;
        double alpha=norm.rho/denom;
        for(int c=first;c<n;c+=stride) {
            b.solution[c].v[i]+=alpha*b.p[c].v[i];
            b.r[c].v[i]-=alpha*b.ap[c].v[i];
        }
        local=preconditioned(a,b,m,options.multilevel,grid);
        auto next=reduceNorms(local,b.sums,grid);
        double beta=next.rho/norm.rho;
        norm=next;
        ++it;
        if(!(norm.weak>target && norm.rho>0 && isfinite(norm.rho))) break;
        for(int c=first;c<n;c+=stride) b.p[c].v[i]=b.ap[c].v[i]+beta*b.p[c].v[i];
        grid.sync();
    }
    if(!blockIdx.x && !threadIdx.x) {
        ++b.stats->calls;
        b.stats->iterations+=it;
        b.stats->maximum=max(b.stats->maximum,it);
        if(!isfinite(norm.rho) || !isfinite(norm.weak) || norm.rho<0 || norm.weak>target) ++b.stats->failures;
    }
}
__global__ void gauge(Grid g,Pressure* p) {
    double v=0;
    for(int c=threadIdx.x;c<g.count;c+=threads) {
        double h=g.cells[c].h;
        v+=p[c].v[0]*h*h*h;
    }
    double mean=blockSum(v);
    for(int c=threadIdx.x;c<g.count;c+=threads) p[c].v[0]-=mean;
}

// Two independent sequences: first-stage impulses, and differences
// between the two Heun stages. Four equispaced samples give the quadratic
// least-squares predictor with coefficients (9,-3,-5,3)/4, newest first.
__global__ void extrapolate(int n,const Pressure* past,Pressure* q,int count,int head,bool difference) {
    int k=blockIdx.x*blockDim.x+threadIdx.x,c=k/8,i=k%8;
    if(c>=n) return;
    constexpr double weights[4][4]={{1},{2,-1},{4./3,1./3,-2./3},{2.25,-.75,-1.25,.75}};
    double p=difference ? q[c].v[i] : 0.;
    for(int j=0;j<count;j++)
        p+=weights[count-1][j]*past[(4*int(difference)+((head+3-j)%4))*n+c].v[i];
    q[c].v[i]=p;
}
__global__ void remember(int n,Pressure* past,const Pressure* q,int head,bool difference) {
    int k=blockIdx.x*blockDim.x+threadIdx.x,c=k/8,i=k%8;
    if(c>=n) return;
    int j=head*n+c;
    if(difference) past[4*n+j].v[i]=q[c].v[i]-past[j].v[i];
    else past[j].v[i]=q[c].v[i];
}

template<class T>
__global__ void rhs(Grid grid,const Vec<T>* u,bool derivative,Pressure* r) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<grid.count) r[c]=divergence(grid,u,c,derivative);
}
template<class T>
__global__ void correct(Grid grid,Vec<T>* u,const Pressure* p,const double* w,const double* dw,bool derivative) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*grid.count) return;
    Point g=gradient(grid,p,k/nodes,k%nodes);
    if constexpr(std::is_same_v<T,double>) u[k]=u[k]-g*w[k];
    else {
        for(int a=0;a<3;a++) {
            if(!derivative) {
                u[k][a].v-=w[k]*g[a];
                // Implicit differentiation of (B w G) p = B u*.
                // The tangent solve will use B(du* - dw Gp).
                if(dw) u[k][a].d-=dw[k]*g[a];
            } else u[k][a].d-=w[k]*g[a];
        }
    }
}
}

Projection::Projection(PressureOptions options) : options_(options) {
    if(!(options.tolerance>0 && options.tolerance<1 && options.maxIterations>0 &&
         options.multilevel>=0 && std::isfinite(options.multilevel)))
        throw std::invalid_argument("invalid PCG options");
    int device,sms,active,supported;
    gpu::check(cudaGetDevice(&device),"get device");
    gpu::check(cudaDeviceGetAttribute(&supported,cudaDevAttrCooperativeLaunch,device),"cooperative kernel support");
    if(!supported) throw std::runtime_error("3D pressure requires CUDA cooperative launch");
    gpu::check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device),"SM count");
    gpu::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,pcg,threads,0),"CG occupancy");
    capacity_=sms*active;
    sums_.resizeDiscard(3*capacity_);
    clearStats();
}
void Projection::prepare(Grid grid,const double* w,const double* dw,bool newGrid) {
    if(newGrid || q_.size()!=size_t(grid.count)) previous_=head_=0;
    if(options_.multilevel>0) {
        if(newGrid || q_.size()!=size_t(grid.count)) hierarchy_.build(grid);
        hierarchy_.weights(grid,w);
    }
    weight_=w;
    direction_=dw;
    matrix_.prepare(grid,w);
    q_.resizeDiscard(grid.count);
    r_.resizeDiscard(grid.count);
    p_.resizeDiscard(grid.count);
    ap_.resizeDiscard(grid.count);
}
template<class T>
void Projection::project(Vec<T>* u,Stage stage) {
    auto a=matrix_.view();
    auto g=a.grid;
    int resident=std::min(capacity_,blocks(8*g.count));
    constexpr bool dual=std::is_same_v<T,Dual>;
    if constexpr(dual) dq_.resizeDiscard(g.count);
    for(int pass=0;pass<(dual ? 2 : 1);pass++) {
        auto q=pass ? dq_.data() : q_.data();
        rhs<<<blocks(g.count),threads>>>(g,u,pass!=0,r_.data());
        bool sequential=stage!=Stage::Independent;
        bool corrector=stage==Stage::Corrector;
        bool warm=sequential && (previous_ || corrector);
        if(sequential) history_[pass].resizeDiscard(8*g.count);
        if(warm) {
            if(previous_) extrapolate<<<blocks(8*g.count),threads>>>(g.count,history_[pass].data(),
                                                                       q,previous_,head_,corrector);
            matrix_.multiply(q,ap_.data());
        }
        Workspace b{r_.data(),p_.data(),ap_.data(),q,sums_.data(),stats_.data(),warm};
        auto m=hierarchy_.view();
        void* args[]={&a,&b,&options_,&m};
        gpu::check(cudaLaunchCooperativeKernel(pcg,resident,threads,args),"octree pressure CG");
        gauge<<<1,threads>>>(g,q);
        correct<<<blocks(nodes*g.count),threads>>>(g,u,q,weight_,direction_,pass!=0);
        if(sequential) remember<<<blocks(8*g.count),threads>>>(g.count,history_[pass].data(),q,head_,corrector);
    }
    if(stage==Stage::Corrector) {
        previous_=std::min(previous_+1,4);
        head_=(head_+1)%4;
    }
    gpu::check(cudaGetLastError(),"project octree velocity");
}
template void Projection::project(Point*,Stage);
template void Projection::project(Tangent*,Stage);
} // namespace diffibm::three
