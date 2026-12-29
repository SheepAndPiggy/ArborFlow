#include "remap.cuh"
#include "common.cuh"
#include "mixed_rule.cuh"
#include <climits>
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
// One CTA per common polytope. The eight polygons, never the entire
// mixed matrix, live in shared memory. Integrate in destination space.
template<class T>
__global__ void mixed(Overlay<T> map,Space<T> from,const Field<T>* field,Space<T> to,
                      weak::Moments<T>* rows,double* coverage,int* error) {
    int i=blockIdx.x,k=threadIdx.x;
    auto& pair=map.pairs[i];
    auto n=map.current.slab.normal;
    extern __shared__ double buf[];
    auto faces=reinterpret_cast<Polygon<T>*>(buf);
    auto tmp=reinterpret_cast<weak::Term<T>*>(faces+8);
    if(k<8)common::polygon(pair,n,k,faces[k],error);
    auto o=common::anchor(pair,n);
    int old=from.domain.group[pair.source],current=to.domain.group[pair.target];
    auto& a=from.mass[old];
    auto& b=to.mass[current];
    weak::Sum<T> sum;
    __syncthreads();
    for(int face=0;face<8;face++) {
        auto& p=faces[face];
        for(int j=2;j<p.count;j++) {
            auto x=p.point[0]-o,y=p.point[j-1]-o,z=p.point[j]-o;
            T volume=dot(x,cross(y,z))/6.;
            #pragma unroll 1
            for(int r=k;r<((common::mixedCount+weak::nq-1)/weak::nq)*weak::nq;r+=weak::nq) {
                weak::Term<T> term{};
                if(r<common::mixedCount) {
                    auto q=common::mixedRule[r];
                    auto sample=o+x*q.x+y*q.y+z*q.z;
                    auto xi=a.chart.local(sample-pair.shift);
                    auto v=evaluate(field[old],xi,a.chart.grad,a.cubic).u;
                    term.x=b.chart.local(sample);
                    term.source=to.frame->project(from.frame->world(v));
                    term.mean=term.source;
                    term.prescribed=1.;
                    term.weight(volume*q.w,b.cubic);
                }
                sum.template add<true,true>(tmp,term);
            }
        }
    }
    sum.template store<false>(rows[i],tmp);
    if(!k) {
        // Atomic sums are only an independent validity check. Neither the
        // remapped coefficients nor their tangents depend on this order.
        double v=value(rows[i].prescribed[0]);
        if(!(v>0. && isfinite(v)))atomicOr(error,32);
        atomicAdd(coverage+pair.source,v);
        atomicAdd(coverage+map.old.fluid.count+pair.target,v);
    }
}

template<class T>
__global__ void verify(Mesh<T> a,Mesh<T> b,const double* coverage,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=a.count+b.count)return;
    double v=value(i<a.count?a.cells[i].volume:b.cells[i-a.count].volume);
    if(!(coverage[i]>0. && fabs(coverage[i]-v)<=1.e-9*v))atomicOr(error,i<a.count ? 64:128);
}

// A wall basis does not contain a constant. Add the minimum mass-norm
// correction along the Riesz representative of the integral, preserving
// all strong trace conditions. Interior constants already give the mean.
template<class T>
__global__ void project(Overlay<T> map,Space<T> to,const weak::Moments<T>* rows,
                        Vec<T>* output,MeanConstraint<T>* means) {
    int c=blockIdx.x,k=threadIdx.x;
    auto& g=to.domain.groups[c];
    auto& a=to.mass[c];
    extern __shared__ double buf[];
    auto raw=reinterpret_cast<Vec<T>*>(buf);
    auto y=raw+32;
    auto w=y+32;
    Vec<T> v{};
    if(k<=nodes)for(int j=0;j<g.count;j++) {
        int i=to.domain.member[g.first+j];
        for(Offset pos=map.start[i];pos<map.start[i+1];pos++)v=v+rows[pos].v[k];
    }
    raw[k]=v;
    __syncwarp();
    if(k<nodes) {
        Vec<T> coeff{};
        for(int j=a.first();j<=k;j++)for(int d=0;d<3;d++)
            coeff[d]=coeff[d]+a.inverse(k,j,d)*raw[j][d];
        y[k]=coeff;
        w[k]=a.meanTest(k);
    }
    __syncwarp();
    if(k<3) {
        T sum=0.,norm=0.;
        for(int j=a.first();j<nodes;j++) {
            sum=sum+w[j][k]*y[j][k];
            norm=norm+w[j][k]*w[j][k];
        }
        T integral=raw[nodes][k],gap=integral-sum;
        means[c].integral[k]=integral;
        means[c].defect[k]=gap;
        raw[0][k]=gap/norm;
    }
    __syncwarp();
    if(k<nodes) {
        auto result=y[k];
        for(int d=0;d<3;d++)result[d]=result[d]+w[k][d]*raw[0][d];
        y[k]=result;
        output[c*nodes+k]=result;
    }
    __syncwarp();
    if(!k) {
        T energy=0.;
        for(int j=0;j<nodes;j++)energy=energy+.5*dot(y[j],y[j]);
        means[c].energy=energy;
    }
}

// The world-axis momentum functional M in orthonormal coordinates.
template<class T>
__global__ void integral(Space<T> s,int axis,Vec<T>* u) {
    int c=blockIdx.x,k=threadIdx.x;
    if(k>=nodes)return;
    auto a=s.mass[c].meanTest(k);
    for(int d=0;d<3;d++)a[d]=a[d]*s.frame->e[d][axis];
    u[c*nodes+k]=a;
}

template<class T> struct Partial {
    Vec<T> gap;
    T xx,xy,yy,mapped,energy;
};

// M is imposed only along periodic axes. For each nonperiodic axis the
// linear pressure test already fixes momentum through the prescribed
// normal flux. Reject incompatible data instead of forcing that moment.
template<bool final,class T>
__global__ void totals(Space<T> s,const MeanConstraint<T>* means,const Vec<T>* u,
                       int x,int y,const Vec<T>* a,const Vec<T>* b,T* weights,
                       TransferReport<T>* report,int* error) {
    int k=threadIdx.x,n=s.domain.count;
    Partial<T> p{};
    for(int i=k;i<n*nodes;i+=blockDim.x) {
        int c=i/nodes,j=i%nodes;
        auto m=s.mass[c].meanTest(j);
        if(!j) {
            p.gap=p.gap+means[c].integral;
            p.mapped=p.mapped+means[c].energy;
        }
        auto v=u[i];
        for(int d=0;d<3;d++)p.gap[d]=p.gap[d]-v[d]*m[d];
        p.energy=p.energy+.5*dot(v,v);
        if constexpr(!final) {
            if(x>=0)p.xx=p.xx+dot(a[i],a[i]);
            if(y>=0) {
                p.xy=p.xy+dot(a[i],b[i]);
                p.yy=p.yy+dot(b[i],b[i]);
            }
        }
    }
    extern __shared__ double buf[];
    auto data=reinterpret_cast<Partial<T>*>(buf);
    data[k]=p;
    for(int w=blockDim.x/2;w;w/=2) {
        __syncthreads();
        if(k<w) {
            auto q=data[k+w];
            p.gap=p.gap+q.gap;
            p.xx=p.xx+q.xx;p.xy=p.xy+q.xy;p.yy=p.yy+q.yy;
            p.mapped=p.mapped+q.mapped;p.energy=p.energy+q.energy;
            data[k]=p;
        }
    }
    if(k)return;
    auto gap=s.frame->world(p.gap);
    if constexpr(final) {
        report->remainingGap=gap;
        report->finalEnergy=p.energy;
        if(!(value(dot(gap,gap))<1.e-18*(1.+value(p.mapped))) ||
           !isfinite(value(p.energy)) || !isfinite(tangent(p.energy)))atomicOr(error,2);
    } else {
        report->projectedGap=gap;
        report->mappedEnergy=p.mapped;
        report->projectedEnergy=p.energy;
        weights[0]=weights[1]=T(0.);
        if(x<0)return;
        if(!(value(p.xx)>0.)) {atomicOr(error,1);return;}
        if(y<0)weights[0]=gap[x]/p.xx;
        else {
            T det=p.xx*p.yy-p.xy*p.xy;
            if(!(value(det)>1.e-12*value(p.xx*p.yy))) {atomicOr(error,1);return;}
            weights[0]=(p.yy*gap[x]-p.xy*gap[y])/det;
            weights[1]=(p.xx*gap[y]-p.xy*gap[x])/det;
        }
    }
}

template<class T>
__global__ void correct(int n,Vec<T>* u,const Vec<T>* a,const Vec<T>* b,const T* weights,bool two) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    auto v=u[i]+a[i]*weights[0];
    if(two)v=v+b[i]*weights[1];
    u[i]=v;
}
}

template<class T>
void Remap<T>::apply(Overlay<T> map,Space<T> from,const Vec<T>* u,Space<T> to,Vec<T>* result) {
    if(!u || !result || map.count<1 || !map.pairs || !map.start ||
       map.old.fluid.cells!=from.domain.mesh.cells || map.current.fluid.cells!=to.domain.mesh.cells)
        throw std::invalid_argument("incompatible sharp remap");
    if(map.old.fluid.count>INT_MAX-map.current.fluid.count)throw std::overflow_error("remap piece count");
    int n=map.old.fluid.count+map.current.fluid.count;
    field_.resizeDiscard(from.domain.count);moments_.resizeDiscard(map.count);
    coverage_.resizeDiscard(n);coverage_.fillBytes(0);
    means_.resizeDiscard(to.domain.count);
    status_.resizeDiscard(1);status_.fillBytes(0);
    reconstruct(from,u,field_.data());
    constexpr auto bytes=8*sizeof(Polygon<T>)+weak::nq*sizeof(weak::Term<T>);
    mixed<<<map.count,weak::nq,bytes>>>(map,from,field_.data(),to,moments_.data(),coverage_.data(),status_.data());
    verify<<<blocks(n),threads>>>(map.old.fluid,map.current.fluid,coverage_.data(),status_.data());
    gpu::check(cudaGetLastError(),"sharp mixed mass");
    int flags=status_.download()[0];
    if(flags)throw std::runtime_error("invalid or incomplete volume transfer: "+std::to_string(flags));
    project<<<to.domain.count,32,96*sizeof(Vec<T>)>>>(map,to,moments_.data(),result,means_.data());
    gpu::check(cudaGetLastError(),"sharp mean-constrained transfer");
}

template<class T>
void Remap<T>::constrain(Overlay<T> map,Space<T> s,Projection<T>& solver,Vec<T>* u,const T* bc) {
    int n=s.domain.count,x=-1,y=-1;
    for(int d=0;d<3;d++)if(map.current.tree.grid.isPeriodic(d)) {
        if(x<0)x=d;
        else y=d;
    }
    report_.resizeDiscard(1);coefficients_.resizeDiscard(2);status_.fillBytes(0);
    // For Q the orthogonal homogeneous projection, the minimum-norm
    // correction is Q M (M^T Q M)^-1 times the missing momentum.
    for(int d:{x,y})if(d>=0) {
        auto& column=d==x?first_:second_;
        column.resizeDiscard(n*nodes);
        integral<<<n,32>>>(s,d,column.data());
        solver.project(column.data(),nullptr,1.e-11,1.e-12,4096);
    }
    solver.project(u,bc,1.e-11,1.e-12,4096);
    auto a=first_.data(),b=second_.data();
    auto w=coefficients_.data();
    constexpr auto bytes=threads*sizeof(Partial<T>);
    totals<false><<<1,threads,bytes>>>(s,means_.data(),u,x,y,a,b,w,report_.data(),status_.data());
    if(x>=0)correct<<<blocks(n*nodes),threads>>>(n*nodes,u,a,b,w,y>=0);
    totals<true><<<1,threads,bytes>>>(s,means_.data(),u,x,y,a,b,w,report_.data(),status_.data());
    gpu::check(cudaGetLastError(),"constrained velocity transfer");
    if(status_.download()[0])throw std::runtime_error("transfer momentum incompatible with boundary data");
}
template class Remap<double>;
template class Remap<Dual>;
} // namespace arborflow::three::sharp
