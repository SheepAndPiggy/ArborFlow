#include "projection.cuh"
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace arborflow::three::sharp {
namespace {
// Exact block of E^T A E, where E adds three dependent pressure modes.
// Only the centre incidence contributes the 8x8 identity. Duplicate
// subfaces and periodic self incidences contribute their slope terms.
template<class T>
__device__ double recoveredBlock(Coupling<T> g,NormalBlocks a,int c,int i,int j) {
    int first=g.start[c],last=g.start[c+1];
    double sum=0.;
    for(int l=first;l<last;l++) {
        auto left=g.link[l];
        auto x=value(g.recovery[left.reverse].w[i]);
        for(int r=first;r<last;r++) {
            auto right=g.link[r];
            auto b=a.find(left.peer,right.peer,extended);
            if(!b)continue;
            auto y=value(g.recovery[right.reverse].w[j]);
            if(l==first && r==first)sum+=b[i+extended*j];
            for(int d=0;d<3;d++) {
                if(l==first)sum+=b[i+extended*(np+d)]*y[d];
                if(r==first)sum+=x[d]*b[np+d+extended*j];
                for(int e=0;e<3;e++)sum+=x[d]*b[np+d+extended*(np+e)]*y[e];
            }
        }
    }
    return sum;
}

// Without a static cache the cheaper diagonal retains separate subface
// contributions. This approximation affects only the preconditioner.
template<class T>
__global__ void diagonal(Coupling<T> g,NormalBlocks aCache,double* R,Iteration* info) {
    int c=blockIdx.x,i=threadIdx.x/8,j=threadIdx.x%8;
    __shared__ double a[8][8];
    double sum=0.;
    if(g.square && aCache.values)sum=recoveredBlock(g,aCache,c,i,j);
    else for(int r=g.start[c];r<g.start[c+1];r++) {
        auto& b=g.block[g.link[r].reverse];
        for(int k=0;k<nodes;k++)sum+=dot(value(b.a[i][k]),value(b.a[j][k]));
    }
    a[i][j]=sum;
    __syncthreads();
    if(!threadIdx.x) {
        for(int k=0;k<8;k++)for(int h=0;h<=k;h++) {
            double x=a[k][h];
            for(int v=0;v<h;v++)x-=a[k][v]*a[h][v];
            if(k==h) {
                if(!(x>0.)) {atomicExch(&info->status,-1);return;}
                a[k][k]=sqrt(x);
            } else a[k][h]=x/a[h][h];
        }
        for(int k=0;k<8;k++)for(int h=k;h<8;h++) {
            double x=k==h;
            for(int v=k;v<h;v++)x-=a[h][v]*R[64*c+8*v+k];
            R[64*c+8*h+k]=x/a[h][h];
        }
    }
}

__device__ double2 reduce(double2 x) {
    __shared__ double2 part[threads/32];
    int i=threadIdx.x,l=i%32;
    for(int j=16;j;j/=2) {
        x.x+=__shfl_down_sync(0xffffffff,x.x,j);
        x.y+=__shfl_down_sync(0xffffffff,x.y,j);
    }
    if(!l)part[i/32]=x;
    __syncthreads();
    if(i==0)for(int j=1;j<threads/32;j++){x.x+=part[j].x;x.y+=part[j].y;}
    return x;
}

template<class T>
__device__ bool positive(const Symmetric<T>& h) {
    auto x=h.column(0),y=h.column(1),z=h.column(2);
    T d=dot(x,cross(y,z));
    return value(x.x)>0. && value(x.x*y.y-x.y*x.y)>0. && value(d)>0. &&
           isfinite(value(d)) && isfinite(tangent(d)) && isfinite(tangent(h.square()));
}

template<class T>
__global__ void start(int n,const T* div,const T* bc,double* r,double* x,Iteration* info,bool derivative,bool open,
                      const Symmetric<T>* metric) {
    double2 sums{};
    for(int k=threadIdx.x;k<n*np;k+=threads) {
        T b=div[k]-(bc?bc[k]:T(0.));
        r[k]=derivative?tangent(b):value(b);
        x[k]=0.;
        if(!open && k%np==0) {sums.x+=r[k];sums.y+=fabs(r[k]);}
    }
    auto total=reduce(sums);
    if(!threadIdx.x) {
        *info={};
        info->compatibility=total.x;
        if(!(fabs(total.x)<=1.e-10*(1.+total.y)))info->status=-2;
        if(metric && !positive(*metric))info->status=-6;
    }
}

// Do not let a stale extrapolation relax the convergence criterion.
// The prescribed-flux check has already passed. In a closed domain
// form the small residual first, then remove its constant component.
// Subtracting separately reduced means loses accuracy for a good seed.
template<class T>
__global__ void seed(Partition<T> m,const double* guess,const double* ag,
                     double* r,double* x,Iteration* info) {
    if(info->status)return;
    __shared__ double drift;
    __shared__ int take;
    double2 sums{};
    if(!m.mesh.open)for(int i=threadIdx.x;i<m.count;i+=threads)sums.x+=r[i*np]-ag[i*np];
    auto mean=reduce(sums);
    if(!threadIdx.x)drift=mean.x/m.count;
    __syncthreads();
    sums={};
    for(int k=threadIdx.x;k<np*m.count;k+=threads) {
        double v=value(m.groups[k/np].volume);
        double a=r[k]-(k%np==0?info->compatibility/m.count:0.);
        double b=(r[k]-ag[k])-(k%np==0?drift:0.);
        sums.x+=a*a/v;
        sums.y+=b*b/v;
    }
    auto norm=reduce(sums);
    if(!threadIdx.x)info->predicted=take=isfinite(norm.y) && norm.y<norm.x;
    __syncthreads();
    if(take)for(int k=threadIdx.x;k<np*m.count;k+=threads) {
        x[k]=guess[k];
        r[k]=(r[k]-ag[k])-(k%np==0?drift:0.);
    }
}

// Norm in physical units; the reduction is over a bounded number of
// CTAs. The arithmetic mean of the constant pressure entries fixes
// the single gauge. A genuinely incompatible imposed flux is rejected.
template<bool initial,class T>
__global__ void precondition(Partition<T> m,const double* R,double* r,double* z,
                             double2* partial,const Iteration* info) {
    if(!initial && info->status)return;
    double2 sums{};
    for(int c=blockIdx.x*threads+threadIdx.x;c<m.count;c+=gridDim.x*threads) {
        auto v=R+c*64;
        double a[np]{},b[np]{};
        if(initial && !info->predicted)r[c*np]-=info->compatibility/m.count;
        double norm=0.;
        for(int i=0;i<np;i++) {
            double y=r[c*np+i];
            norm+=y*y;
            for(int j=i;j<np;j++)a[j]+=v[j*8+i]*y;
        }
        for(int i=0;i<np;i++) {
            for(int j=i;j<np;j++)b[i]+=v[j*8+i]*a[j];
            z[c*np+i]=b[i];
            sums.x+=a[i]*a[i];
        }
        sums.y+=norm/value(m.groups[c].volume);
    }
    auto s=reduce(sums);
    if(!threadIdx.x)partial[blockIdx.x]=s;
}

template<bool initial>
__global__ void residual(int n,const double2* sums,Iteration* info,double rtol,double atol) {
    if(info->status)return;
    double2 a{};
    for(int i=threadIdx.x;i<n;i+=threads) {a.x+=sums[i].x;a.y+=sums[i].y;}
    auto sum=reduce(a);
    if(!threadIdx.x) {
        if(initial)info->initial=sqrt(sum.y);
        else ++info->steps;
        info->remaining=sqrt(sum.y);
        if(!isfinite(sum.x+sum.y))info->status=-3;
        else if(info->remaining<=fmax(atol,rtol*info->initial))info->status=1;
        else if(!(sum.x>0.))info->status=-4;
        info->beta=initial?0.:sum.x/info->rho;
        info->rho=sum.x;
    }
}

__global__ void updateDirection(int n,const double* z,double* p,const Iteration* info) {
    int k=blockIdx.x*threads+threadIdx.x;
    if(k<n && !info->status)p[k]=z[k]+info->beta*p[k];
}

__global__ void stepLength(int n,const Point* v,const double* p,const double* ap,Iteration* info) {
    if(info->status)return;
    double2 a{};
    if(v)for(int i=threadIdx.x;i<n*nodes;i+=threads)a.x+=dot(v[i],v[i]);
    else for(int i=threadIdx.x;i<n*np;i+=threads)a.x+=p[i]*ap[i];
    auto sum=reduce(a);
    if(!threadIdx.x) {
        if(!(sum.x>0. && isfinite(sum.x)))info->status=-5;
        else info->alpha=info->rho/sum.x;
    }
}

__global__ void axpy(int n,const double* p,const double* ap,double* x,double* r,const Iteration* info) {
    int k=blockIdx.x*threads+threadIdx.x;
    if(k<n && !info->status) {
        x[k]+=info->alpha*p[k];
        r[k]-=info->alpha*ap[k];
    }
}

template<class T>
__global__ void fixGauge(int n,double* x,T* q,bool derivative,bool open) {
    double2 a{};
    for(int i=threadIdx.x;i<n;i+=threads)a.x+=x[i*np];
    auto sum=reduce(a);
    __shared__ double mean;
    if(!threadIdx.x)mean=open?0.:sum.x/n;
    __syncthreads();
    for(int k=threadIdx.x;k<n*np;k+=threads) {
        double v=x[k]-(k%np==0?mean:0.);
        x[k]=v;
        if constexpr(std::is_same_v<T,double>)q[k]=v;
        else if(derivative)q[k].d=v;
        else q[k]={v,0.};
    }
}

template<class T,class V>
__global__ void weight(int n,const Symmetric<T>* metric,Vec<V>* x) {
    int k=blockIdx.x*threads+threadIdx.x;
    if(k>=n)return;
    if constexpr(std::is_same_v<T,V>)x[k]=applyMetric(*metric,x[k]);
    else x[k]=applyMetric(primalMetric(*metric),x[k]);
}

template<class T,class V>
__global__ void correct(int n,Vec<T>* u,const Vec<V>* g) {
    int k=blockIdx.x*threads+threadIdx.x;
    if(k>=n)return;
    if constexpr(std::is_same_v<T,V>)u[k]=u[k]-g[k];
    else for(int j=0;j<3;j++)u[k][j].d-=g[k][j];
}
}

template<class T>
Projection<T>::Projection(Coupling<T> op,bool cache,MatrixWork* scratch,const Symmetric<T>* metric)
    :cache_(cache),metric_(metric) {
    rebuild(op,scratch);
}

template<class T>
void Projection<T>::rebuild(Coupling<T> op,MatrixWork* scratch) {
    if(metric_ && (op.space.rotating || op.space.domain.mesh.axis<0))
        throw std::invalid_argument("affine pressure requires a scalar annular basis");
    op_=op;
    int n=op.space.domain.count;
    inverse_.resizeDiscard(64ull*n);
    iteration_.fillBytes(0);
    if(cache_) {
        MatrixWork local;
        matrix_.build(op,scratch ? *scratch:local,metric_!=nullptr);
    }
    diagonal<<<n,64>>>(op,matrix_.view(),inverse_.data(),iteration_.data());
    if(iteration_.download()[0].status)throw std::runtime_error("rank-deficient pressure diagonal");
    r_.resizeDiscard(np*n);p_.resizeDiscard(np*n);z_.resizeDiscard(np*n);x_.resizeDiscard(np*n);
    ap_.resizeDiscard(np*n);q_.resizeDiscard(np*n);rhs_.resizeDiscard(np*n);
    if(cache_)configureGrid();
    partial_.resizeDiscard(std::max(2*grid_,std::min(blocks(n),512)));
    if(op.square) {
        expanded_.resizeDiscard(extended*n);
        extendedRhs_.resizeDiscard(extended*n);
        if(cache_)product_.resizeDiscard(extended*n);
    }
    if(!cache_ || std::is_same_v<T,Dual>)work_.resizeDiscard(nodes*n);
    correction_.resizeDiscard(nodes*n);
}

template<class T>
void Projection<T>::apply(const double* p) {
    if(matrix_.bytes() && op_.square) {
        expandPressure(op_,p,expanded_.data());
        matrix_.multiply(expanded_.data(),product_.data());
        restrictPressure(op_,product_.data(),ap_.data());
    } else if(matrix_.bytes())matrix_.multiply(p,ap_.data());
    else {
        gradient(op_,p,work_.data(),expanded_.data());
        int n=op_.space.domain.count*nodes;
        if(metric_)weight<<<blocks(n),threads>>>(n,metric_,work_.data());
        divergence(op_,work_.data(),ap_.data(),expanded_.data());
    }
}

template<class T>
void Projection<T>::project(Vec<T>* u,const T* bc,double rtol,double atol,int limit,const double* guess) {
    if(!u || !(rtol>0 && rtol<1 && atol>=0 && std::isfinite(atol)) || limit<1)
        throw std::invalid_argument("invalid sharp projection arguments");
    int n=op_.space.domain.count,dofs=n*np,parts=std::min(blocks(n),512);
    auto info=iteration_.data();
    // Reuse the reference preconditioner. Only K^T H K changes with
    // pose, and both the primal and linearized solves use its values.
    if(metric_ && cache_)matrix_.updateMetric(op_,metric_);
    constexpr int passes=std::is_same_v<T,double> ? 1 : 2;
    for(int pass=0;pass<passes;pass++) {
        // On pass two u.d already includes -dK*q. Differentiating K^T u
        // adds dK^T*u. Both passes use the same primal pressure operator.
        divergence(op_,u,rhs_.data(),extendedRhs_.data());
        start<<<1,threads>>>(n,rhs_.data(),bc,r_.data(),x_.data(),info,pass,op_.space.domain.mesh.open,metric_);
        if(!pass && guess) {
            apply(guess);
            seed<<<1,threads>>>(op_.space.domain,guess,ap_.data(),r_.data(),x_.data(),info);
        }
        precondition<true><<<parts,threads>>>(op_.space.domain,inverse_.data(),r_.data(),z_.data(),partial_.data(),info);
        residual<true><<<1,threads>>>(parts,partial_.data(),info,rtol,atol);
        gpu::check(cudaMemcpyAsync(p_.data(),z_.data(),dofs*sizeof(double),cudaMemcpyDeviceToDevice),"PCG seed");
        auto& state=stats_[pass];
        if(grid_)iterate(rtol,atol,limit);
        state=iteration_.download()[0];
        for(int j=0;!grid_ && j<limit && state.status==0;j++) {
            apply(p_.data());
            stepLength<<<1,threads>>>(n,(cache_ || metric_)?nullptr:work_.data(),p_.data(),ap_.data(),info);
            axpy<<<blocks(dofs),threads>>>(dofs,p_.data(),ap_.data(),x_.data(),r_.data(),info);
            precondition<false><<<parts,threads>>>(op_.space.domain,inverse_.data(),r_.data(),z_.data(),partial_.data(),info);
            residual<false><<<1,threads>>>(parts,partial_.data(),info,rtol,atol);
            updateDirection<<<blocks(dofs),threads>>>(dofs,z_.data(),p_.data(),info);
            if((j+1)%16==0 || j+1==limit)state=iteration_.download()[0];
        }
        if(state.status!=1)
            throw std::runtime_error("sharp pressure failed: code="+std::to_string(state.status)+
                " steps="+std::to_string(state.steps)+" residual="+std::to_string(state.remaining));
        fixGauge<<<1,threads>>>(n,x_.data(),q_.data(),bool(pass),op_.space.domain.mesh.open);
        if(!pass) {
            gradient(op_,q_.data(),correction_.data(),extendedRhs_.data());
            if(metric_)weight<<<blocks(nodes*n),threads>>>(nodes*n,metric_,correction_.data());
            correct<<<blocks(nodes*n),threads>>>(nodes*n,u,correction_.data());
        } else {
            // Only H*K*dq remains. The first correction already
            // includes the derivative of H*K at fixed q.
            gradient(op_,x_.data(),work_.data(),expanded_.data());
            if(metric_)weight<<<blocks(nodes*n),threads>>>(nodes*n,metric_,work_.data());
            correct<<<blocks(nodes*n),threads>>>(nodes*n,u,work_.data());
        }
        gpu::check(cudaGetLastError(),"sharp pressure correction");
    }
}
template class Projection<double>;
template class Projection<Dual>;
} // namespace arborflow::three::sharp
