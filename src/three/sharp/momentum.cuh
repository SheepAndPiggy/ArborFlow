#pragma once
#include "field.cuh"
#include "affine_map.cuh"
#include "tip_modes.cuh"
#include "laplace_trace.cuh"
#include "column.cuh"
#include "tetrahedron.cuh"
#include <stdexcept>

namespace arborflow::three::sharp {

enum class Diffusion { Symmetric, Laplace };
enum class Penalty { Area, Trace };
template<class T> struct Transport {
    T viscosity,cw; // cw=0 disables WALE
    Diffusion form=Diffusion::Symmetric;
    Penalty penalty=Penalty::Area;
};

template<class T> struct Exchange {
    // From left to right, or outward from the fluid at a boundary.
    // The pressure impulse from the joint projection is separate.
    Vec<T> momentum;
    T mass,upwind;
    Vec<T> shear{};
};

namespace weak {
template<class Data>
inline constexpr bool tipModes=requires(const Data& d) {d.edgeTests;};

template<class T>
__device__ void reduceTip(TipVector<T> a,Term<T>* memory,TipVector<T>* output) {
    auto tmp=reinterpret_cast<TipVector<T>*>(memory);
    int k=threadIdx.x;
    tmp[k]=a;
    __syncthreads();
    if(k<tipCount) {
        T sum=0.;
        for(int i=0;i<nq;i++)sum=sum+tmp[i][k];
        (*output)[k]=sum;
    }
    __syncthreads();
}

template<class T>
__device__ T effective(Transport<T> p,const Field<T>& f,const three::Gradient<T>& g) {
    if(value(p.cw)==0.)return p.viscosity;
    return p.viscosity+f.filter2*wale(g,strain(g).square(),1.,p.cw);
}

template<class T>
__device__ Vec<T> apply(Symmetric<T> a,Vec<T> b) {
    return a.column(0)*b.x+a.column(1)*b.y+a.column(2)*b.z;
}

template<class T>
__device__ Vec<T> traction(const three::Gradient<T>& g,Vec<T> n,T mu,Diffusion form) {
    if(form==Diffusion::Laplace)return (g.col[0]*n.x+g.col[1]*n.y+g.col[2]*n.z)*mu;
    return apply(strain(g),n)*(2.*mu);
}

template<bool moving,class T>
__device__ Vec<T> stressFlux(const three::Gradient<T>& physical,Vec<T> n,T mu,Diffusion form,
                             const AffineStage<T>* map) {
    if constexpr(moving)return map->inverse.world(traction(physical,map->conormal(n),mu,form));
    else return traction(physical,n,mu,form);
}

template<bool moving,class T,class Data>
__device__ void volumeTerm(Term<T>& q,const Field<T>& f,const Axes<T>& d,bool cubic,Transport<T> p,
                           const AffineStage<T>* map,T w,Vec<T>* force,
                           const Data& data,Vec<T> point,TipVector<T>& extra) {
    auto s=evaluate(f,q.x,d,cubic);
    auto physical=s.grad;
    if constexpr(moving) {
        physical=map->gradient(s.grad);
        q.source=q.source-map->connection(s.u);
    }
    if(force)*force=*force+q.source*w;
    // With a singular lifting only advection uses the total velocity.
    // The analytic Stokes pair has its own regularized volume source.
    if constexpr(tipModes<Data>)data.volume(point,s,f.mean,q.source,w,extra);
    auto mu=effective(p,f,physical);
    // Mean-subtracted skew pair. The matching surface term makes the
    // constant test reduce to the net common flux on every free cell.
    for(int i=0;i<3;i++) {
        q.mean=q.mean+s.grad.col[i]*(.5*s.u[i]);
        q.flux[i]=(s.u-f.mean)*(.5*dot(s.u,d.e[i]))-stressFlux<moving>(physical,d.e[i],mu,p.form,map);
    }
    q.source=q.source-q.mean;
}

template<class T>
__device__ Vec<T> boxSample(int i,const Mass<T>& a,T& weight) {
    Gauss8 x(i&7),y((i>>3)&7),q(i>>6);
    weight=a.integral[0]*(x.w*y.w*q.w);
    auto z=a.chart.origin;
    Vec<T> xi{2.*x.point-1.,2.*y.point-1.,2.*q.point-1.};
    for(int d=0;d<3;d++) {
        auto g=a.chart.grad.e[d];
        z=z+g*(xi[d]/dot(g,g));
    }
    return z;
}

template<bool initial,bool columns,class T,class Data>
__global__ void volume(Space<T> s,const Field<T>* field,Transport<T> p,Data data,
                       double time,Moments<T>* out,bool compact,Vec<T>* integrated) {
    int id=blockIdx.x,tid=threadIdx.x;
    if constexpr(tipModes<Data>)if(!tid)data.edgeTests[id]={};
    bool right=id%2;
    auto& f=s.domain.mesh.faces[id/2];
    int cell=right ? f.right:f.left;
    if(cell<0)return;
    int c=s.domain.group[cell];
    auto& a=s.mass[c];
    auto d=directions(a.chart,*s.frame);
    auto& piece=s.domain.mesh.cells[cell];
    bool box=compact && a.rectangular;
    int axis=s.domain.mesh.axis;
    bool extrude=axis>=0 && !box;
    bool prism=tipModes<Data> && compact && !box;
    // A single rectangular piece can be integrated once, without
    // pyramids. Its remaining incidences still receive surface terms.
    // A straight slit is prismatic along the span verified by
    // TipAdvance. Integrate all subfaces on one cap, also at 2:1.
    if((box && piece.face[0]!=(right ? -1:1)*(id/2+1)) ||
       (extrude && value(f.normal[axis])*(right ? -1.:1.)<.5) ||
       (prism && value(dot(f.normal,s.frame->e[1]))*(right ? -1.:1.)<.5)) {
        if(tid<=nodes)out[id].v[tid]={};
        if(tid<extended)out[id].prescribed[tid]=0.;
        if(!tid && integrated)integrated[id]={};
        return;
    }
    Vec<T> force{};
    TipVector<T> extra{};
    auto centre=piece.centre;
    auto v=f.vertex(0,right);
    T h=dot(v-centre,f.normal)*(right ? -1.:1.);
    Sum<T> sum;
    extern __shared__ double buf[];
    auto tmp=reinterpret_cast<Term<T>*>(buf);
    TriangleRule q(tid);
    int patches=box?1:extrude?f.tiles:f.polygon.count-2;
    int direction=2;
    // boxSample varies chart z. In an annular chart the physical
    // extrusion axis is local y, in a bulk chart the axes coincide.
    if constexpr(columns) {
        if(extrude)direction=value(a.chart.grad.e[1][axis])!=0.?1:axis;
        if(prism)for(int j=0;j<3;j++)if(value(dot(a.chart.grad.e[j],f.normal))!=0.)direction=j;
    }
    for(int i=0;i<patches;i++) {
        Column<T> column{};
        Vec<T> average{};
        Vec<T> b{},e{},ray{};
        T jac=0.;
        if(!box && !extrude) {
            b=f.vertex(i+1,right);e=f.vertex(i+2,right);
            if(prism) {
                ray=q.point(v,b,e);
                jac=(2.*h*q.w)*dot(f.normal,cross(b-v,e-v));
            } else {
                jac=h*dot(f.normal,cross(b-v,e-v));
                ray=q.point(v,b,e)-centre;
            }
        }
        #pragma unroll 1
        for(int k=0;k<(compact && !box && !extrude && !prism ? (tetraPoints+nq-1)/nq:8);k++) {
            Vec<T> x;
            T w;
            if(prism) {
                Gauss8 g(k);
                x=ray-f.normal*((right?-2.:2.)*h*g.point);
                w=jac*g.w;
            } else if(extrude) {
                auto node=f.samples[i*nq+tid];
                Gauss8 gauss(k);
                x=node.x;
                x[axis]=x[axis]-(right?f.shift[axis]:0.)-piece.height*gauss.point;
                w=node.weight*(piece.height*gauss.w);
            } else if(!compact) {
                Gauss8 radial(k);
                x=centre+ray*radial.point;
                w=jac*(q.w*radial.w*radial.point*radial.point);
            } else if(box)x=boxSample(k*nq+tid,a,w);
            else {
                int l=k*nq+tid;
                auto r=l<tetraPoints ? tetrahedron12[l]:TetraPoint{.25,.25,.25,0.};
                x=centre+(v-centre)*r.x+(b-centre)*r.y+(e-centre)*r.z;
                w=jac*(r.w/6.);
            }
            Term<T> term{};
            term.x=a.chart.local(x);
            auto point=s.frame->project(x);
            if constexpr(initial) {
                term.source=data.velocity(point,time);
                if constexpr(tipModes<Data>)data.initial(point,term.source,w,extra);
            }
            else {
                term.source=data.force(point,time);
                volumeTerm<affine::active<Data>>(term,field[c],d,a.cubic,p,affine::stage<T>(data,time),
                                                 w,integrated?&force:nullptr,data,point,extra);
            }
            term.weight(w,a.cubic,a.lift);
            if constexpr(columns) {
                column.add(term,direction);
                average=average+term.mean;
            } else sum.template add<initial>(tmp,term,a.lift);
        }
        if constexpr(columns)reinterpret_cast<Stack<T>*>(buf)->add(sum,column,average,direction,a.lift);
    }
    sum.template store<false>(out[id],tmp);
    if constexpr(tipModes<Data>)reduceTip(extra,tmp,data.edgeTests+id);
    if(integrated) {
        tmp[tid].source=force;
        __syncthreads();
        if(!tid) {
            Vec<T> total{};
            for(int i=0;i<nq;i++)total=total+tmp[i].source;
            integrated[id]=total;
        }
    }
}

template<class T>
__device__ Term<T> surfaceTerm(const Field<T>& f,Vec<T> x,const Axes<T>& d,Vec<T> u,
                             Vec<T> n,T h,Vec<T> flux,Vec<T> jump,T mu,Diffusion form) {
    Term<T> q{};
    q.x=x;
    q.mean=(u+f.mean)*(-.5*h);
    q.source=-q.mean-flux;
    for(int i=0;i<3;i++) {
        auto v=d.e[i];
        q.flux[i]=jump*(mu*dot(n,v));
        if(form==Diffusion::Symmetric)q.flux[i]=q.flux[i]+n*(mu*dot(jump,v));
    }
    return q;
}

template<bool moving,bool liftActive,class T>
__device__ Exchange<T> numericalFlux(Space<T> s,const Field<T>* field,Transport<T> p,int c,int r,
                                     Vec<T> uB,Vec<T> x,Vec<T> y,Vec<T> n,Term<T>& a,Term<T>& b,
                                     const TraceBound<T>* bounds,const AffineStage<T>* map,Vec<T> lift) {
    auto& l=field[c];
    auto dl=directions(s.mass[c].chart,*s.frame);
    auto u=evaluate(l,x,dl,s.mass[c].cubic);
    if constexpr(moving)u.grad=map->gradient(u.grad);
    T mu=effective(p,l,u.grad);
    auto stress=stressFlux<moving>(u.grad,n,mu,p.form,map);
    auto v=uB;
    T eta=l.penalty*mu,mur=mu;
    Axes<T> dr{};
    if(r>=0) {
        auto& right=field[r];
        dr=directions(s.mass[r].chart,*s.frame);
        auto z=evaluate(right,y,dr,s.mass[r].cubic);
        if constexpr(moving)z.grad=map->gradient(z.grad);
        v=z.u;
        mur=effective(p,right,z.grad);
        stress=(stress+stressFlux<moving>(z.grad,n,mur,p.form,map))*.5;
        T other=right.penalty*mur;
        if(value(other)>value(eta))eta=other;
    }
    if(bounds) {
        // Twice the sufficient scale from the two local trace bounds.
        int axis=s.domain.mesh.axis;
        T left=bounds[c].scale(s.mass[c],n,axis);
        eta=mu*(r<0 ? 4.*left:left+bounds[r].scale(s.mass[r],n,axis));
    }
    // At a prescribed boundary the advecting velocity is the datum,
    // not a blend with the interior. At an interface h matches K^T.
    if constexpr(liftActive){u.u=u.u+lift;v=v+lift;}
    T h=dot(r>=0 ? (u.u+v)*.5:v,n);
    Vec<T> j=u.u-v;
    Vec<T> normal=n;
    T alpha,area2=1.;
    if constexpr(moving) {
        normal=map->weighted(n);
        area2=dot(n,normal);
        alpha=normalPenalty(map->pose.F.world(u.u),map->pose.F.world(v))/root(area2);
    } else alpha=normalPenalty(u.u,v);
    T speed=.5*upwindSpeed(h,alpha,false);
    auto up=j*speed+normal*(alpha*dot(j,n));
    auto penalty=j*area2;
    if(p.form==Diffusion::Symmetric)penalty=penalty+normal*dot(j,n);
    auto flux=(u.u+v)*(.5*h)+up-stress+penalty*eta;
    a=surfaceTerm(l,x,dl,u.u,normal,h,flux,j,r>=0 ? .5*mu:mu,p.form);
    if(r>=0)b=surfaceTerm(field[r],y,dr,v,-normal,-h,-flux,-j,.5*mur,p.form);
    if constexpr(moving)return {flux,h,dot(map->pose.F.world(up),map->pose.F.world(j))};
    return {flux,h,dot(up,j)};
}

template<bool initial,bool rate,class T,class Data>
__global__ void surface(Space<T> s,const Field<T>* field,Transport<T> p,Data data,
                        double time,double target,Moments<T>* out,Exchange<T>* exchange,
                        const TraceBound<T>* bounds=nullptr) {
    int id=blockIdx.x,tid=threadIdx.x;
    auto& m=s.domain;
    auto& f=m.mesh.faces[id];
    bool flip=f.left<0;
    int c=m.group[flip ? f.right:f.left];
    int r=m.other(c,flip ? -id-1:id+1);
    bool wall=f.boundary==Boundary::Lower || f.boundary==Boundary::Upper;
    bool open=f.boundary==Boundary::Outflow;
    if constexpr(tipModes<Data>)if(!tid)data.edgeTests[2*m.mesh.faceCount+id]={};
    if(r==-2 || (initial && f.boundary!=Boundary::Box)) {
        if(!tid)exchange[id]={};
        return;
    }
    auto v=f.vertex(0,flip);
    Vec<T> shift{f.shift.x,f.shift.y,f.shift.z};
    Sum<T> left,right;
    Exchange<T> local{};
    TipVector<T> extra{};
    extern __shared__ double buf[];
    auto tmp=reinterpret_cast<Term<T>*>(buf);
    TriangleRule q(tid);
    bool quad=tipModes<Data> && !f.tiles && f.polygon.count==4;
    int patches=f.tiles ? f.tiles:quad ? 1:f.polygon.count-2;
    for(int i=0;i<patches;i++) {
        Vec<T> point,n;
        T w;
        if(quad) {
            // Map a convex planar quadrilateral once. Opposite edges
            // need not be parallel, so retain the variable Jacobian.
            Gauss8 a(tid&7),b(tid>>3);
            auto u=f.vertex(1,flip)-v,t=f.vertex(3,flip)-v;
            auto k=f.vertex(2,flip)-v-u-t;
            point=v+u*a.point+t*b.point+k*(a.point*b.point);
            w=dot(f.normal,cross(u+k*b.point,t+k*a.point))*(a.w*b.w);
            n=s.frame->project(f.normal)*(flip ? -1.:1.);
        } else if(f.tiles) {
            auto node=f.samples[i*nq+tid];
            w=node.weight;
            point=flip?node.x-shift:node.x;
            n=node.normal*(flip ? -1.:1.);
        } else {
            auto b=f.vertex(i+1,flip),e=f.vertex(i+2,flip);
            point=q.point(v,b,e);
            w=q.w*dot(f.normal,cross(b-v,e-v));
            n=s.frame->project(f.normal)*(flip ? -1.:1.);
        }
        auto x=s.mass[c].chart.local(point);
        Term<T> a{},z{};
        a.x=x;
        if constexpr(!initial) {
            Exchange<T> trace{};
            auto map=affine::stage<T>(data,time);
            if(wall) {
                // Trace of every active test is zero. Only measure the
                // physical stress; no second wall forcing or penalty.
                auto d=directions(s.mass[c].chart,*s.frame);
                auto u=evaluate(field[c],x,d,s.mass[c].cubic);
                if constexpr(affine::active<Data>) {
                    auto N=map->conormal(n);
                    auto stress=-traction(map->gradient(u.grad),N,p.viscosity,p.form);
                    trace.momentum=map->inverse.world(stress);
                    local.shear=local.shear+(stress-N*(dot(N,stress)/dot(N,N)))*w;
                } else {
                    trace.momentum=-traction(u.grad,n,p.viscosity,p.form);
                    local.shear=local.shear+(trace.momentum-n*dot(n,trace.momentum))*w;
                }
            } else if(open) {
                // Natural zero traction. Backflow uses the half-flux
                // that cancels incoming kinetic energy in the skew form.
                auto d=directions(s.mass[c].chart,*s.frame);
                auto u=evaluate(field[c],x,d,s.mass[c].cubic).u;
                T h=dot(u,n);
                trace.mass=h;
                trace.momentum=u*(value(h)<0.?.5*h:h);
                a=surfaceTerm(field[c],x,d,u,n,h,trace.momentum,Vec<T>{},T(0.),p.form);
            } else {
                Vec<T> g{},y{};
                if(r<0)g=data.velocity(s.frame->project(point),time);
                else y=s.mass[r].chart.local(point-shift);
                Vec<T> lift{},basis[tipCount]{};
                if constexpr(tipModes<Data>)if(r>=0)lift=data.surface(s.frame->project(point),basis);
                trace=numericalFlux<affine::active<Data>,tipModes<Data>>(s,field,p,c,r,g,x,y,n,a,z,bounds,map,lift);
                if constexpr(tipModes<Data>)if(r>=0) {
                    // The common flux cancels for a continuous test.
                    auto transport=-(a.mean+z.mean)*w;
                    for(int k=0;k<tipCount;k++)extra[k]=extra[k]+dot(basis[k],transport);
                }
            }
            local.momentum=local.momentum+trace.momentum*w;
            local.mass=local.mass+trace.mass*w;
            local.upwind=local.upwind+trace.upwind*w;
        }
        if(!wall) {
            if(r<0 && !open) {
                auto xB=s.frame->project(point);
                if constexpr(rate)a.prescribed=dot(n,data.rate(xB,target));
                else a.prescribed=dot(n,data.velocity(xB,target));
            }
            a.weight(w,s.mass[c].cubic,s.mass[c].lift);
            left.template add<initial>(tmp,a,s.mass[c].lift);
            if(r>=0) {
                z.weight(w,s.mass[r].cubic,s.mass[r].lift);
                right.template add<initial>(tmp,z,s.mass[r].lift);
            }
        }
    }
    if(!wall)left.template store<true>(out[2*id+int(flip)],tmp);
    if(r>=0)right.template store<true>(out[2*id+1],tmp);
    if constexpr(tipModes<Data>)reduceTip(extra,tmp,data.edgeTests+2*m.mesh.faceCount+id);
    auto shared=reinterpret_cast<Exchange<T>*>(buf);
    shared[tid]=local;
    __syncthreads();
    if(!tid) {
        Exchange<T> total{};
        for(int i=0;i<nq;i++) {
            total.momentum=total.momentum+shared[i].momentum;
            total.mass=total.mass+shared[i].mass;
            total.upwind=total.upwind+shared[i].upwind;
            total.shear=total.shear+shared[i].shear;
        }
        exchange[id]=total;
    }
}
} // namespace weak

template<class T> class Advance;
template<class T> class TipAdvance;

// Data supplies velocity(x,t) for initialization and box boundaries,
// and force(x,t) for the volume. x and all returned vectors are expressed
// in the orthonormal material frame. The two plates are fixed, no slip.
template<class T> class Momentum {
public:
    explicit Momentum(Coupling<T> op,bool compact=true):compact_(compact) {bind(op);}
    void bind(Coupling<T> op) {
        op_=op;s_=op.space;
        haveBounds_=false;
        field_.resizeDiscard(s_.domain.count);
        moments_.resizeDiscard(2ull*s_.domain.mesh.faceCount);
        bc_.resizeDiscard(np*s_.domain.count);
        extendedBc_.resizeDiscard(op.square ? extended*s_.domain.count:0);
        exchange_.resizeDiscard(s_.domain.mesh.faceCount);
    }
    template<class Data>
    void initialize(Vec<T>* u,Data data,double time) {
        assemble<true>(u,data,time,time,{});
    }
    template<class Data>
    void boundary(Data data,double time) {
        moments_.fillBytes(0);
        constexpr auto bytes=weak::nq*sizeof(weak::Term<T>);
        weak::surface<true,false><<<s_.domain.mesh.faceCount,weak::nq,bytes>>>(
            s_,field_.data(),Transport<T>{},data,time,time,moments_.data(),exchange_.data());
        gather(nullptr);
    }
    template<bool rate=false,class Data>
    void residual(const Vec<T>* u,Vec<T>* rhs,Data data,double time,double target,
                  Transport<T> p,Vec<T>* integrated=nullptr) {
        if(p.penalty==Penalty::Trace) {
            if(p.form!=Diffusion::Laplace || Dual(p.cw).v!=0. || Dual(p.cw).d!=0.)
                throw std::invalid_argument("trace penalty requires constant Laplace diffusion");
            if(!haveBounds_) {
                bounds_.resizeDiscard(s_.domain.count);
                traceBounds(s_,bounds_.data());
                haveBounds_=true;
            }
        }
        reconstruct(s_,u,field_.data());
        assemble<false,rate>(rhs,data,time,target,p,integrated);
    }
    Coupling<T> coupling() const {return op_;}
    const T* prescribed() const {return bc_.data();}
    const Exchange<T>* exchanges() const {return exchange_.data();}
private:
    friend class Advance<T>;
    friend class TipAdvance<T>;
    // Reuse the face and reconstruction workspace between projections.
    // This operation never enters a physical time-step residual.
    void fitTrace(const Vec<T>* reference,Vec<T>* projected);
    gpu::DeviceArray<Vec<T>> lift_;
    template<bool initial,bool rate=false,class Data>
    void assemble(Vec<T>* y,Data data,double time,double target,Transport<T> p,Vec<T>* integrated=nullptr) {
        int faces=s_.domain.mesh.faceCount;
        constexpr auto bytes=weak::nq*sizeof(weak::Term<T>);
        if(!initial && compact_ && (s_.domain.mesh.axis>=0 || weak::tipModes<Data>)) {
            weak::volume<initial,true><<<2*faces,weak::nq,sizeof(weak::Stack<T>)>>>(
                s_,field_.data(),p,data,time,moments_.data(),true,integrated);
        } else {
            weak::volume<initial,false><<<2*faces,weak::nq,bytes>>>(
                s_,field_.data(),p,data,time,moments_.data(),compact_,integrated);
        }
        weak::surface<initial,rate><<<faces,weak::nq,bytes>>>(
            s_,field_.data(),p,data,time,target,moments_.data(),exchange_.data(),
            p.penalty==Penalty::Trace?bounds_.data():nullptr);
        gather(y);
    }
    void gather(Vec<T>* y) {
        auto bc=op_.square ? extendedBc_.data():bc_.data();
        weak::collect<<<s_.domain.count,32,32*sizeof(Vec<T>)>>>(s_,moments_.data(),y,bc,op_.width());
        if(op_.square)restrictPressure(op_,bc,bc_.data());
        gpu::check(cudaGetLastError(),"sharp weak momentum");
    }
    Coupling<T> op_;
    Space<T> s_;
    bool compact_;
    bool haveBounds_=false;
    gpu::DeviceArray<TraceBound<T>> bounds_;
    gpu::DeviceArray<Field<T>> field_;
    gpu::DeviceArray<weak::Moments<T>> moments_;
    gpu::DeviceArray<T> bc_,extendedBc_;
    gpu::DeviceArray<Exchange<T>> exchange_;
};

} // namespace arborflow::three::sharp
