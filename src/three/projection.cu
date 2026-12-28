#include "projection.cuh"
#include "transfer.cuh"
#include "warp.cuh"
#include <cooperative_groups.h>
#include <cmath>
#include <algorithm>
#include <type_traits>

namespace arborflow::three {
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

// Add the continuous-space correction sum_l P_l D_l^-1 P_l^T r.
// All eight lanes of a cell traverse the hierarchy together.
__device__ void bpx(Multilevel m,double strength,bool merged,cooperative_groups::grid_group grid) {
    int lane=threadIdx.x%8;
    int first=blockIdx.x*(threads/8)+threadIdx.x/8, stride=gridDim.x*(threads/8);
    unsigned mask=0xffu<<(threadIdx.x%32/8*8);
    grid.sync();
    int depth=m.levels->levels;
    int base=m.levels->begin[0],last=m.levels->end[0];
    // With one or more steps below the root layer this is a complete
    // periodic grid, stored as a contiguous range of internal nodes.
    constexpr int maxCoarse=27; // All eight incidences exist, possibly repeated across z.
    bool local=merged && last-base<=maxCoarse;
    for(int d=depth-1;d>=int(local);d--) {
        for(int c=m.levels->begin[d]+first;c<m.levels->end[d];c+=stride)
            m.restricted[c].v[lane]=restrictChildren(m,c,lane,mask);
        grid.sync();
    }
    if(local && blockIdx.x==0) {
        // Replace two device-wide barriers by block barriers while
        // the other blocks work on the remaining vertex corrections.
        __shared__ BpxReal restricted[maxCoarse][8],corrected[maxCoarse];
        int start=base+threadIdx.x/8;
        for(int c=start;c<last;c+=threads/8)
            restricted[c-base][lane]=restrictChildren(m,c,lane,mask);
        __syncthreads();
        for(int c=start;c<last;c+=threads/8) {
            BpxReal x=restricted[m.nodes[c].incident[lane]-base][lane];
            for(int j=4;j;j/=2) x+=__shfl_down_sync(mask,x,j,8);
            if(!lane) corrected[c-base]=strength*m.scale[c]*x;
        }
        __syncthreads();
        for(int c=start;c<last;c+=threads/8)
            m.prolonged[c].v[lane]=corrected[m.nodes[c].vertex[lane]-base];
    }
    for(int c=first;c<m.levels->count;c+=stride) {
        if(local && c>=base && c<last) continue;
        BpxReal x=0;
        int k=m.nodes[c].incident[lane];
        if(k>=0) x=m.restricted[k].v[lane];
        for(int j=4;j;j/=2) x+=__shfl_down_sync(mask,x,j,8);
        if(!lane) m.correction[c]=strength*m.scale[c]*x;
    }
    grid.sync();
    for(int d=int(local);d<depth;d++) {
        for(int c=m.levels->begin[d]+first;c<m.levels->end[d];c+=stride)
            m.prolonged[c].v[lane]=extend(m,c,lane,mask);
        grid.sync();
    }
}
struct Norms { double rho,weak; };
// The convergence norm is independent of the preconditioner. With the
// normalized modal basis this is the squared physical L2 weak divergence.
__device__ Norms preconditioned(Matrix a, Workspace b, Multilevel m,double strength,
                               cooperative_groups::grid_group grid,double alpha=0) {
    int i=threadIdx.x%8;
    int first=blockIdx.x*(threads/8)+threadIdx.x/8, stride=gridDim.x*(threads/8);
    Norms t{};
    unsigned mask=0xffu<<(threadIdx.x%32/8*8);
    double scale=vertexScale(i);
    for(int c=first;c<a.grid.count;c+=stride) {
        double r=b.r[c].v[i], h=a.grid.cells[c].h;
        // The cell still owns its old product. Finish the PCG update
        // before replacing it with the preconditioned residual.
        if(alpha!=0) {
            b.solution[c].v[i]+=alpha*b.p[c].v[i];
            r-=alpha*b.ap[c].v[i];
            b.r[c].v[i]=r;
        }
        const auto& st=a.layout[c];
        double z=st.first<0 ? r/simpleDiagonal(st,i) : precondition(a.data[st.first+1],r,i);
        b.ap[c].v[i]=z;
        if(strength>0) m.restricted[c].v[i]=hadamard(scale*r,i,mask);
        else t.rho+=r*z;
        t.weak+=r*r/(h*h*h);
    }
    if(strength>0) {
        bpx(m,strength,a.grid.roots>2 && !(a.grid.roots&1) &&
            (a.grid.zRoots()==1 || !(a.grid.zRoots()&1)),grid);
        for(int c=first;c<a.grid.count;c+=stride) {
            double x=extend(m,c,i,mask);
            double z=b.ap[c].v[i]+scale*hadamard(x,i,mask);
            b.ap[c].v[i]=z;
            t.rho+=b.r[c].v[i]*z;
        }
    }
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
template<int residentBlocks>
__global__ void __launch_bounds__(threads,residentBlocks) pcg(Matrix a,Workspace b,PressureOptions options,Multilevel m) {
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
        if(!(denom>0 && isfinite(denom))) {
            grid.sync(); // finish reading the reduction buffer before reusing it
            break;
        }
        double alpha=norm.rho/denom;
        local=preconditioned(a,b,m,options.multilevel,grid,alpha);
        auto next=reduceNorms(local,b.sums,grid);
        double beta=next.rho/norm.rho;
        norm=next;
        ++it;
        if(!(norm.weak>target && norm.rho>0 && isfinite(norm.rho))) break;
        for(int c=first;c<n;c+=stride) b.p[c].v[i]=b.ap[c].v[i]+beta*b.p[c].v[i];
        grid.sync();
    }
    // Fix the additive constant while the cooperative grid is resident.
    // Only the first mode contributes to the volume-weighted pressure mean.
    double integral=0;
    for(int c=blockIdx.x*threads+threadIdx.x;c<n;c+=gridDim.x*threads) {
        double h=a.grid.cells[c].h;
        integral+=b.solution[c].v[0]*h*h*h;
    }
    double mean=gridSum(integral,b.sums+2*gridDim.x,grid)/a.grid.span();
    for(int c=blockIdx.x*threads+threadIdx.x;c<n;c+=gridDim.x*threads)
        b.solution[c].v[0]-=mean;
    if(!blockIdx.x && !threadIdx.x) {
        ++b.stats->calls;
        b.stats->iterations+=it;
        b.stats->maximum=max(b.stats->maximum,it);
        if(!isfinite(norm.rho) || !isfinite(norm.weak) || norm.rho<0 || norm.weak>target) ++b.stats->failures;
    }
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

// One tangential mode of the lifted pressure gradient on an endpoint.
// Use the identical coarse-to-fine trace as gradientLine().
__device__ double endpoint(Grid grid,const Pressure* p,int c,int a,int side,int m) {
    int lo=index(a,m,0),hi=index(a,m,1);
    double grad=2*rt3*p[c].v[hi];
    const auto& f=grid.face(c,2*a+(side>0));
    if(f.piece==4) return grad;
    int j=f.neighbor[0];
    double own=p[c].v[lo]+rt3*side*p[c].v[hi];
    double other=p[j].v[lo]-rt3*side*p[j].v[hi];
    if(f.piece>=0) {
        auto q=childTrace(pressureTrace(p[j],a,-side),f.piece);
        other=m==0 ? q.v[0] : m==1 ? q.v[1] : m==2 ? q.v[2] : q.v[3];
    }
    return grad+side*(f.piece<0 ? 3 : 6)*(other-own);
}
template<class T>
__global__ void correct(Grid grid,Vec<T>* u,const Pressure* p,const double* w,const double* dw,bool derivative) {
    int c=warpCell(),l=cellLane();
    if(c>=grid.count || l>=nodes) return;
    int k=nodes*c+l;
    // Thirty-six coefficients per leaf: three axes, three normal
    // layers and four tangential modes. The 27 Q2 nodes reuse them.
    __shared__ double lines[warpCells][36];
    auto data=lines[threadIdx.x/32];
    if(l<24) {
        int a=l/8,side=l%8<4 ? -1 : 1;
        data[12*a+(side+1)*4+l%4]=endpoint(grid,p,c,a,side,l%4);
    }
    if(l<12) data[12*(l/4)+4+l%4]=2*rt3*p[c].v[index(l/4,l%4,1)];
    __syncwarp(nodeMask);
    Point g;
    for(int a=0;a<3;a++) {
        int j=12*a+4*coordinate(l,a);
        Trace<double> line;
        for(int m=0;m<4;m++) line.v[m]=data[j+m];
        double x=coordinate(l,tangential(a,0))-1.,y=coordinate(l,tangential(a,1))-1.;
        g[a]=line.eval(x,y)/grid.cells[c].h;
    }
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
    gpu::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,pcg<4>,threads,0),"PCG occupancy");
    capacity_=sms*active;
    gpu::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,pcg<6>,threads,0),"compact PCG occupancy");
    compactCapacity_=sms*active;
    if(!capacity_ || !compactCapacity_) throw std::runtime_error("no resident PCG blocks");
    sums_.resizeDiscard(3*std::max(capacity_,compactCapacity_));
    clearStats();
}
void Projection::prepare(Grid grid,const double* w,const double* dw,bool newGrid,const Sources* map) {
    if(previous_ && map) {
        // Keep just the latest stage pair. Higher temporal differences
        // straddling an AMR event can amplify spatial projection error.
        auto old=matrix_.view().grid;
        for(int pass=0;pass<(dw ? 2 : 1);pass++) {
            auto& h=history_[pass];
            resizedHistory_.resizeDiscard(8*grid.count);
            const auto* latest=h.data()+((head_+3)%4)*old.count;
            transferHistory(old,grid,map,latest,resizedHistory_.data());
            h.swap(resizedHistory_);
        }
        previous_=head_=1;
    } else if(newGrid || q_.size()!=size_t(grid.count)) {
        previous_=head_=0;
    }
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
    // Extra blocks hide memory latency when each group must visit many
    // leaves. On short rows the cost of additional grid barriers dominates.
    int groups=blocks(8*g.count);
    bool compact=groups>2*capacity_ && compactCapacity_>capacity_;
    int resident=std::min(compact ? compactCapacity_ : capacity_,groups);
    auto kernel=compact ? pcg<6> : pcg<4>;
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
        gpu::check(cudaLaunchCooperativeKernel(kernel,resident,threads,args),"octree pressure CG");
        correct<<<cellBlocks(g.count),threads>>>(g,u,q,weight_,direction_,pass!=0);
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
} // namespace arborflow::three
