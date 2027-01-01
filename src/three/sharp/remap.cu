#include "remap.cuh"
#include "common.cuh"
#include "mixed_rule.cuh"
#include <climits>
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
// Atomic accumulation is solely a coverage check. Every integral
// contributing to the solution is reduced in deterministic order.
template<class T>
__device__ void coverageOf(const Overlay<T>& map,int i,const weak::Moments<T>* rows,
                           double* coverage,int* error) {
    if(threadIdx.x)return;
    auto& pair=map.pairs[i];
    double v=value(rows[i].prescribed[0]);
    if(!(v>0. && isfinite(v)))atomicOr(error,32);
    atomicAdd(coverage+pair.source,v);
    atomicAdd(coverage+map.old.fluid.count+pair.target,v);
}

// The curved coordinate and rotating vector map are independent of
// the extrusion direction. Three Gauss points integrate products of
// both Q2 axial polynomials, even on a shorter common interval.
template<class T>
__global__ void mixedRings(const __grid_constant__ Overlay<T> map,Space<T> from,
                           const Field<T>* field,Space<T> to,weak::Moments<T>* rows,
                           double* coverage,int* error,bool material) {
    int i=blockIdx.x,k=threadIdx.x,axis=map.current.rings.axis;
    auto& pair=map.pairs[i];
    // Regridding an affine map never transports a point to another X.
    if(material)for(int d=0;d<3;d++)
        if(value(pair.shift[d])!=0. || tangent(pair.shift[d])!=0.) {
            if(!k)atomicOr(error,512);
            return;
        }
    int donor=from.domain.group[pair.source];
    auto& a=from.mass[donor];
    auto& b=to.mass[to.domain.group[pair.target]];
    extern __shared__ double buf[];
    auto tmp=reinterpret_cast<weak::Term<T>*>(buf);
    weak::Sum<T> sum;
    for(Offset t=map.tileStart[i];t<map.tileStart[i+1];t++) {
        auto& tile=map.tiles[t];
        auto node=radial::sample(tile,map.current.rings,{},k);
        T h=tile.z1-tile.z0;
        #pragma unroll 1
        for(int j=0;j<3;j++) {
            auto p=node.x;
            p[axis]=tile.z0+h*(.5+(j-1)*sqrt(.15));
            auto xi=a.chart.local(p-pair.shift);
            weak::Term<T> term{};
            term.x=b.chart.local(p);
            // Both fields use the same components, including for a
            // common affine pullback with an identical scalar basis.
            term.source=evaluate(field[donor],xi,a.chart.grad,a.cubic).u;
            term.mean=term.source;
            term.prescribed=1.;
            term.weight(node.weight*h*(j==1?4./9.:5./18.),b.cubic,b.lift);
            sum.template add<true,true>(tmp,term,b.lift);
        }
    }
    sum.template store<false>(rows[i],tmp);
    coverageOf(map,i,rows,coverage,error);
}

// One CTA per common polytope. Only its boundary polygons live in
// shared memory. Integrate in destination space.
template<class T>
__global__ void mixed(Overlay<T> map,Space<T> from,const Field<T>* field,Space<T> to,
                      weak::Moments<T>* rows,double* coverage,int* error) {
    int i=blockIdx.x,k=threadIdx.x;
    auto& pair=map.pairs[i];
    auto n=map.current.slab.normal;
    extern __shared__ double buf[];
    auto faces=reinterpret_cast<Polygon<T>*>(buf);
    int sides=pair.strip<0?8:10;
    auto tmp=reinterpret_cast<weak::Term<T>*>(faces+sides);
    if(pair.strip<0) {
        if(k<8)common::polygon(pair,n,k,faces[k],error);
    } else if(k<10)common::plateFace(pair,n,map.current.plate,k,faces[k],error);
    auto o=common::anchor(pair,n);
    int old=from.domain.group[pair.source],current=to.domain.group[pair.target];
    auto& a=from.mass[old];
    auto& b=to.mass[current];
    weak::Sum<T> sum;
    __syncthreads();
    if(pair.strip>=0) {
        // The old centre line can pass outside a clipped tip. A convex
        // combination of the retained vertices stays on the fluid side.
        if(!k) {
            Vec<T> sum{};
            int count=0;
            for(int i=0;i<sides;i++)for(int j=0;j<faces[i].count;j++) {
                sum=sum+(faces[i].point[j]-o);++count;
            }
            if(!count)atomicOr(error,16);
            tmp[0].source=count?o+sum*(1./count):o;
        }
        __syncthreads();
        o=tmp[0].source;
        __syncthreads();
    }
    for(int face=0;face<sides;face++) {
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
    coverageOf(map,i,rows,coverage,error);
}

template<class T>
__global__ void verify(Mesh<T> a,Mesh<T> b,const double* coverage,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=a.count+b.count)return;
    double v=value(i<a.count?a.cells[i].volume:b.cells[i-a.count].volume);
    if(!(coverage[i]>0. && fabs(coverage[i]-v)<=1.e-9*v))atomicOr(error,i<a.count ? 64:128);
}

// Each column is the physical integral of a mass-orthonormal vector
// mode. Only the rotating wall basis couples different components.
template<class T>
__device__ Axes<T> integrals(const Mass<T>& a,int k) {
    if(!a.lift.frame) {
        auto w=a.meanTest(k);
        return {{{w.x,0.,0.},{0.,w.y,0.},{0.,0.,w.z}}};
    }
    Axes<T> result{};
    for(int j=0;j<=k;j++) {
        auto w=a.momentMap(j);
        for(int d=0;d<3;d++)result.e[d]=result.e[d]+w.e[d]*a.inverse(k,j,d);
    }
    return result;
}

template<class T>
__device__ Vec<T> physical(Vec<T> v,const AffineStage<T>* frame) {
    return frame?frame->pose.F.world(v):v;
}

// A wall basis does not contain a constant. Add the minimum mass-norm
// correction along the Riesz representative of the integral, preserving
// all strong trace conditions. Interior constants already give the mean.
// For a common scalar basis, the constant G = F^T F cancels from both
// the mixed mass equations and the three simultaneous mean constraints.
template<class T>
__global__ void project(Overlay<T> map,Space<T> to,const weak::Moments<T>* rows,
                        Vec<T>* output,MeanConstraint<T>* means,int* error,const AffineStage<T>* frame) {
    int c=blockIdx.x,k=threadIdx.x;
    auto& g=to.domain.groups[c];
    auto& a=to.mass[c];
    extern __shared__ double buf[];
    auto raw=reinterpret_cast<Vec<T>*>(buf);
    auto y=raw+32;
    auto w=reinterpret_cast<Axes<T>*>(y+32);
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
        w[k]=integrals(a,k);
    }
    __syncwarp();
    if(k<3) {
        T sum=0.;
        Vec<T> row{};
        for(int j=a.first();j<nodes;j++) {
            auto col=w[j].e;
            Vec<T> test{col[0][k],col[1][k],col[2][k]};
            sum=sum+dot(test,y[j]);
            row=row+w[j].world(test);
        }
        T integral=raw[nodes][k],gap=integral-sum;
        means[c].integral[k]=integral;
        means[c].defect[k]=gap;
        raw[0][k]=a.lift.frame?gap:gap/row[k];
        raw[k+1]=row;
    }
    __syncwarp();
    if(a.lift.frame && !k) {
        // Solve (M M^T) z = gap for the three physical moments together.
        auto a0=raw[1],a1=raw[2],a2=raw[3],gap=raw[0];
        auto column=cross(a1,a2);
        T det=dot(a0,column);
        if(!(value(det)>1.e-12*value(a0.x*a1.y*a2.z)) ||
           !isfinite(value(det)) || !isfinite(tangent(det)))atomicOr(error,256);
        else raw[0]=(column*gap.x+cross(a2,a0)*gap.y+cross(a0,a1)*gap.z)*(1./det);
    }
    __syncwarp();
    if(k<nodes) {
        auto result=y[k]+w[k].project(raw[0]);
        y[k]=result;
        output[c*nodes+k]=result;
    }
    __syncwarp();
    if(!k) {
        T energy=0.;
        for(int j=0;j<nodes;j++) {
            auto v=physical(y[j],frame);
            energy=energy+.5*dot(v,v);
        }
        means[c].energy=energy;
    }
}

// The world-axis momentum functional M in orthonormal coordinates.
template<class T>
__global__ void integral(Space<T> s,int axis,Vec<T>* u) {
    int c=blockIdx.x,k=threadIdx.x;
    if(k>=nodes)return;
    Vec<T> e{};e[axis]=1.;
    u[c*nodes+k]=integrals(s.mass[c],k).project(s.frame->project(e));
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
                       TransferReport<T>* report,int* error,const AffineStage<T>* frame) {
    int k=threadIdx.x,n=s.domain.count;
    Partial<T> p{};
    for(int i=k;i<n*nodes;i+=blockDim.x) {
        int c=i/nodes,j=i%nodes;
        auto m=integrals(s.mass[c],j);
        if(!j) {
            p.gap=p.gap+means[c].integral;
            p.mapped=p.mapped+means[c].energy;
        }
        auto v=u[i];
        p.gap=p.gap-m.world(v);
        v=physical(v,frame);
        p.energy=p.energy+.5*dot(v,v);
        if constexpr(!final) {
            if(x>=0) {
                auto ax=physical(a[i],frame);
                p.xx=p.xx+dot(ax,ax);
                if(y>=0) {
                    auto ay=physical(b[i],frame);
                    p.xy=p.xy+dot(ax,ay);
                    p.yy=p.yy+dot(ay,ay);
                }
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
    auto gap=physical(s.frame->world(p.gap),frame);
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
void Remap<T>::apply(Overlay<T> map,Space<T> from,const Vec<T>* u,Space<T> to,Vec<T>* result,
                     const AffineStage<T>* frame) {
    if(!u || !result || map.count<1 || !map.pairs || !map.start ||
       map.old.fluid.cells!=from.domain.mesh.cells || map.current.fluid.cells!=to.domain.mesh.cells)
        throw std::invalid_argument("incompatible sharp remap");
    if(map.old.fluid.count>INT_MAX-map.current.fluid.count)throw std::overflow_error("remap piece count");
    if(frame) {
        int axis=to.domain.mesh.axis;
        if(axis<0 || from.rotating || to.rotating)
            throw std::invalid_argument("affine transfer requires scalar bases on annuli");
        for(int d=0;d<3;d++)if(map.current.tree.grid.isPeriodic(d)!=(d==axis))
            throw std::invalid_argument("only the invariant affine axis may be periodic");
    }
    int n=map.old.fluid.count+map.current.fluid.count;
    field_.resizeDiscard(from.domain.count);moments_.resizeDiscard(map.count);
    coverage_.resizeDiscard(n);coverage_.fillBytes(0);
    means_.resizeDiscard(to.domain.count);
    status_.resizeDiscard(1);status_.fillBytes(0);
    reconstruct(from,u,field_.data());
    constexpr auto bytes=weak::nq*sizeof(weak::Term<T>);
    bool rings=to.domain.mesh.axis>=0;
    if(rings) {
        if(!map.tileStart || !map.tiles)throw std::invalid_argument("missing annular quadrature");
        mixedRings<<<map.count,weak::nq,bytes>>>(
            map,from,field_.data(),to,moments_.data(),coverage_.data(),status_.data(),frame!=nullptr);
    } else {
        int sides=map.current.fluid.plate<0?8:10;
        mixed<<<map.count,weak::nq,bytes+sides*sizeof(Polygon<T>)>>>(
            map,from,field_.data(),to,moments_.data(),coverage_.data(),status_.data());
    }
    verify<<<blocks(n),threads>>>(map.old.fluid,map.current.fluid,coverage_.data(),status_.data());
    gpu::check(cudaGetLastError(),"sharp mixed mass");
    int flags=status_.download()[0];
    if(flags&512)throw std::invalid_argument("nonzero material displacement during affine transfer");
    if(flags)throw std::runtime_error("invalid or incomplete volume transfer: "+std::to_string(flags));
    project<<<to.domain.count,32,160*sizeof(Vec<T>)>>>(
        map,to,moments_.data(),result,means_.data(),status_.data(),frame);
    gpu::check(cudaGetLastError(),"sharp mean-constrained transfer");
    if(rings && status_.download()[0])throw std::runtime_error("singular vector integral constraint");
}

template<class T>
void Remap<T>::constrain(Overlay<T> map,Space<T> s,Projection<T>& solver,Vec<T>* u,const T* bc,
                         const AffineStage<T>* frame) {
    int n=s.domain.count,x=-1,y=-1;
    for(int d=0;d<3;d++)if(map.current.tree.grid.isPeriodic(d)) {
        if(x<0)x=d;
        else y=d;
    }
    report_.resizeDiscard(1);coefficients_.resizeDiscard(2);status_.fillBytes(0);
    // Q is orthogonal in G. For the invariant periodic axis G^-1 M = M,
    // so Q M still gives the constrained integral representative. Its
    // squared norm in totals must use G, even if M itself is unchanged.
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
    totals<false><<<1,threads,bytes>>>(s,means_.data(),u,x,y,a,b,w,report_.data(),status_.data(),frame);
    if(x>=0)correct<<<blocks(n*nodes),threads>>>(n*nodes,u,a,b,w,y>=0);
    totals<true><<<1,threads,bytes>>>(s,means_.data(),u,x,y,a,b,w,report_.data(),status_.data(),frame);
    gpu::check(cudaGetLastError(),"constrained velocity transfer");
    if(status_.download()[0])throw std::runtime_error("transfer momentum incompatible with boundary data");
}
template class Remap<double>;
template class Remap<Dual>;
} // namespace arborflow::three::sharp
