#pragma once
#include <arborflow/three/solver.cuh>
#include "three/ibm.cuh"
#include "three/tangential_layer.cuh"
#include "three/sample.cuh"
#include <algorithm>
#include <cmath>
#include <cub/block/block_reduce.cuh>

namespace channel_model {
using namespace arborflow::three;
enum class Treatment { None, Stress, Enriched, NonEquilibrium, Profile, Gradient, ProfileGradient };
constexpr bool usesProfile(Treatment w) {
    return w==Treatment::Profile || w==Treatment::ProfileGradient;
}
constexpr bool usesGradient(Treatment w) {
    return w==Treatment::NonEquilibrium || w==Treatment::Gradient || w==Treatment::ProfileGradient;
}

// Spalding's composite law, y+ = Y(u+). The derivative is used both
// by Newton and by the implicit tangent of u+ Y(u+) = U d / nu.
__device__ inline double spalding(double x,double& slope) {
    constexpr double k=.41,E=9.8;
    double s=k*x, t=expm1(s)-s-.5*s*s;
    slope=1+k*t/E;
    return x+(t-s*s*s/6)/E;
}
template<class T>
__device__ Vec<T> stress(Vec<T> v,double height,T nu) {
    v.y=0;
    T sq=dot(v,v);
    if(value(sq)*height*height<1e-12*value(nu)*value(nu)) return v*(nu/height);
    T speed=root(sq),re=speed*height/nu;
    double r=value(re);
    // Both the viscous bound and log estimate start on the high side.
    double x=fmin(sqrt(r),log1p(9.8*r)/.41+1),slope;
    for(int i=0;i<16;i++) {
        double y=spalding(x,slope);
        double delta=(x*y-r)/(y+x*slope);
        x-=delta;
        if(fabs(delta)<=1e-13*x) break;
    }
    double y=spalding(x,slope);
    T up=scalar<T>({x,tangent(re)/(y+x*slope)});
    return v*(speed/(up*up));
}

// The channel is planar and grid-aligned. Keep each tangential DG trace
// separate. A column has three solid and two fluid elements ordered in
// the direction of the inward fluid normal.
struct Column { int cell[5],sign; };
__global__ void indexColumns(Grid g,int n,Column* columns,unsigned* count) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    auto cell=g.cells[c];
    int sign=fabs(cell.lo.y-.25)<1e-12 ? 1 :
             fabs(cell.lo.y+cell.h-.75)<1e-12 ? -1 : 0;
    if(!sign || fabs(n*cell.h-1)>1e-10) return;
    Column a{};
    a.sign=sign;
    a.cell[3]=c;
    int down=sign==1 ? 2 : 3;
    for(int j=2;j>=0;j--) {
        auto side=g.face(a.cell[j+1],down);
        if(side.piece!=-1) return;
        a.cell[j]=side.neighbor[0];
    }
    auto up=g.face(c,down^1);
    if(up.piece!=-1) return;
    a.cell[4]=up.neighbor[0];
    int id=__double2int_rn(cell.lo.x*n)+n*__double2int_rn(cell.lo.z*n);
    columns[id+(sign==1 ? 0 : n*n)]=a;
    atomicAdd(count,1u);
}

__device__ inline int address(Column a,int row,int j,int t) {
    return nodes*a.cell[row]+node(1,a.sign==1 ? j : 2-j,t%3,t/3);
}
constexpr double match=.0625; // delta/4
template<class T>
__device__ Vec<T> edgeVelocity(Grid g,int n,Column a,int t,const Vec<T>* u,double distance=match) {
    auto p=g.cells[a.cell[3]].node(node(1,0,t%3,t/3));
    Vec<T> x{p.x,a.sign==1 ? .25+distance : .75-distance,p.z};
    bool ok=true;
    return interpolate<T>(g,n,u,x,nullptr,ok);
}
template<class T>
__device__ Vec<T> matchingStress(Grid g,int n,Column a,int t,const Vec<T>* u,T nu) {
    return stress(edgeVelocity(g,n,a,t,u),match,nu);
}

template<class T> using Layers=enrichment::Band<T,32>;
#if __has_include(<SurfaceQueries3D.cuh>)
// In this planar test the other plate lies at 8*match. The column
// centre fixes the octree segments for all nine tangential traces.
template<class T>
__global__ void partitionPlanes(Grid g,int n,const Column* columns,Layers<T>* bands,unsigned* invalid) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=2*n*n) return;
    auto a=columns[c];
    auto p=g.cells[a.cell[3]].node(13);
    Vec<T> origin{p.x,a.sign==1 ? .25 : .75,p.z};
    Vec<T> normal{0.,double(a.sign),0.};
    auto b=enrichment::partition<T,32>(g,{},origin,normal,T(match),.25/n);
    if(b.status!=enrichment::BandStatus::Valid || b.count<2) atomicAdd(invalid,1u);
    bands[c]=b;
}
#endif

template<class T>
__device__ Vec<T> layerInput(Vec<T> edge,Vec<T> seed,T nu) {
    T squared=dot(seed,seed);
    T scale=value(squared)>1.e-40 ? root(root(squared))/nu : T(0.);
    return {edge.x,scale,edge.z};
}

template<class T>
__global__ void sampleEdges(Grid g,int n,const Column* columns,const Vec<T>* velocity,T nu,Vec<T>* values,Vec<T>* extra) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=18*n*n) return;
    auto edge=edgeVelocity(g,n,columns[k/9],k%9,velocity);
    extra[k]=edgeVelocity(g,n,columns[k/9],k%9,velocity,.6*match);
    values[k]=layerInput(edge,stress(edge,match,nu),nu);
}

// Estimate the basis scale from the local matching velocity. A constant
// imposed acceleration g gives d(tau)/dy=-g, separately on both plates.
template<class T>
__global__ void layerStress(int n,const Layers<T>* bands,T nu,Vec<T> drive,double factor,Vec<T>* values) {
    int k=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(k>=18*n*n) return;
    auto v=values[k];
    auto m=enrichment::matchedMoments(bands[k/9],v.y);
    T x=(v.x*nu+drive.x*m.load)/m.compliance;
    T z=(v.z*nu+drive.z*m.load)/m.compliance;
    if(threadIdx.x%32==0) values[k]=Vec<T>{x,0.,z}*factor;
}
template<class T>
__global__ void twoStress(int n,const Layers<T>* bands,T nu,Vec<T> drive,Vec<T>* values,const Vec<T>* extra) {
    int k=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(k>=18*n*n) return;
    auto v=values[k];
    T scale=v.y;
    auto u=extra[k];
    v.y=u.y=0.;
    // The imposed channel drive represents the mean pressure drop.
    // No wall-normal component may enter the two tangential balances.
    drive.y=0.;
    T ramp=enrichment::rampLength(nu,dot(drive,drive),T(match));
    auto shear=enrichment::twoHeight(bands[k/9],scale,nu,T(.6*match),ramp,-drive,u,v).shear;
    if(threadIdx.x%32==0) values[k]=shear;
}
template<class T>
__global__ void correct(WallStage<T> s,const Column* columns,int n,Vec<T>* history,
                        double dt,Vec<T> drive,T nu,Vec<T>* traction,Vec<T>* defect,bool enriched) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=18*n*n) return;
    auto a=columns[k/9];
    int t=k%9;
    Vec<T> jump{},offset{};
    double h=1./n;
    for(int row=0;row<5;row++) for(int j=0;j<3;j++) {
        int i=address(a,row,j,t);
        T w=h*weight(j);
        if(s.oldProjected) offset=offset+(s.velocity[i]-s.oldProjected[i])*w;
        // Subtract only the immersed impulse. The drive is physical in
        // the fluid and must not be included in the modelled traction.
        jump=jump+(s.candidate[i]-s.trial[i]+drive*(dt*(1-s.boundary[i].mu0)))*w;
    }
    if(s.oldProjected) history[k]=offset;
    else offset=history[k];
    auto correction=-(jump+offset)*(1/h);
    correction.y=0; // BDIM and pressure retain normal enforcement
    if(traction) {
        auto edge=edgeVelocity(s.grid,n,a,t,s.velocity);
        auto seed=stress(edge,match,nu);
        traction[k]=enriched ? layerInput(edge,seed,nu) : seed*(-dt/h);
    }
    defect[k]=correction*(weight(t%3)*weight(t/3));
}

// Each plane is homogeneous. Replace its mean tangential constraint
// by the modelled stress while retaining BDIM damping of fluctuations.
// Local wall stress is evaluated from the local matching velocity.
template<class T>
__global__ void meanDefect(int count,const Vec<T>* values,Vec<T>* out) {
    using Reduce=cub::BlockReduce<Vec<T>,threads>;
    __shared__ typename Reduce::TempStorage storage;
    int side=blockIdx.y;
    Vec<T> s{};
    for(int k=blockIdx.x*threads+threadIdx.x;k<count;k+=gridDim.x*threads)
        s=s+values[side*count+k];
    s=Reduce(storage).Sum(s);
    if(!threadIdx.x) out[side*gridDim.x+blockIdx.x]=s;
}
template<class T>
__global__ void impose(int n,const Column* columns,const Vec<T>* mean,
                       const Vec<T>* traction,Vec<T>* field,double factor) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=18*n*n) return;
    int c=k/9,t=k%9;
    auto a=columns[c];
    auto correction=traction[k]*factor+mean[c/(n*n)]*(1./(n*n));
    // Smooth compact profile sin^2(pi d / 2h). The sum of GLL weights
    // over the two fluid elements is exactly h, including both traces.
    for(int row=3;row<=4;row++) for(int j=0;j<3;j++) {
        int i=address(a,row,j,t);
        field[i]=field[i]+correction*(.5*(row==3 ? j : 2-j));
    }
}

// Invert y+ = Y(u+) for a physical distance. Differentiate the
// implicit root, so the result does not depend on the iteration count.
template<class T>
__device__ T velocityPlus(T y) {
    double r=value(y),slope;
    double x=fmin(r,log1p(9.8*r)/.41+1);
    for(int i=0;i<16;i++) {
        double f=spalding(x,slope);
        double d=(f-r)/slope;
        x-=d;
        if(fabs(d)<=1e-13*x) break;
    }
    spalding(x,slope);
    return scalar<T>({x,tangent(y)/slope});
}
template<class T>
__device__ Vec<T> midpoint(Vec<T> tau,Vec<T> edge,double h,T nu) {
    T norm2=dot(tau,tau);
    auto v=edge*.5;
    if(value(norm2)>1e-40) {
        T ut=root(root(norm2)),y=h*ut/nu;
        v=v+tau*((velocityPlus(y*.5)-velocityPlus(y)*.5)/ut);
    }
    return v;
}
// The first fluid element has endpoints 0 and h, and one midpoint.
// Add the wall-law departure from its secant at h/2. This respects
// no slip and keeps the measured outer trace at h. Continuity gives
// a quadratic wall-normal leading term. Reflect the tangential field
// oddly and the normal component evenly into the two ghost elements.
template<class T>
__global__ void profile(Grid g,int n,const Column* columns,const Boundary<T>* band,
                        const Vec<T>* u,Vec<T>* v,T nu) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=18*n*n) return;
    auto a=columns[k/9];
    int t=k%9;
    auto tau=matchingStress(g,n,a,t,u,nu);
    auto mid=midpoint(tau,u[address(a,3,2,t)],1./n,nu);
    auto far=u[address(a,4,2,t)].y;
    for(int j=0;j<3;j++) for(int layer=0;layer<2;layer++) {
        int m=layer*2+j;
        int i=address(a,3+layer,j,t);
        auto vel=m==0 ? Vec<T>{} : m==1 ? mid : u[i];
        double z=m*.25,s=z*z*(3-2*z);
        vel.y=far*((1-s)*z*z)+u[i].y*s;
        v[i]=vel;
        int ghost=address(a,2-layer,2-j,t);
        auto w=band[ghost].extension;
        v[ghost]={-vel.x*w,vel.y*w,-vel.z*w};
    }
}

// Retain projected normal fluctuations at fluid nodes. Only W is
// reflected. Do not overwrite either the projected state or RT1 flux.
template<class T>
__global__ void mirror(int n,const Column* columns,const Boundary<T>* b,const Vec<T>* u,Vec<T>* v) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=18*n*n) return;
    auto a=columns[k/9];
    int t=k%9;
    for(int row=0;row<2;row++) for(int j=0;j<3;j++) {
        int i=address(a,3+row,j,t),r=address(a,2-row,2-j,t);
        Vec<T> w=v[i];
        w.y=u[i].y;
        if(!row && !j) w={};
        v[i]=w;
        v[r]=Vec<T>{-w.x,w.y,-w.z}*b[r].extension;
    }
}

// A Q2 endpoint gradient is (-3w0 + 4wm - wh)/h. Adjust just the
// plane mean of wm. Leave both endpoints and the fluctuations intact.
template<class T>
__global__ void slopeDefect(Grid g,int n,const Column* columns,const Vec<T>* v,T nu,Vec<T>* out,const Vec<T>* cache) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=18*n*n) return;
    auto a=columns[k/9];
    int t=k%9;
    auto tau=cache ? cache[k] : matchingStress(g,n,a,t,v,nu);
    auto diff=tau*(1./(n*nu))+v[address(a,3,0,t)]*3.-v[address(a,3,1,t)]*4.+v[address(a,3,2,t)];
    diff.y=0;
    out[k]=diff*(.25*weight(t%3)*weight(t/3));
}
template<class T>
__global__ void addSlope(int n,const Column* columns,const Vec<T>* correction,Vec<T>* v) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=18*n*n) return;
    auto a=columns[k/9];
    int t=k%9;
    auto delta=correction[(k/9)/(n*n)]*(1./(n*n));
    auto& m=v[address(a,3,1,t)];
    auto& mirror=v[address(a,2,1,t)];
    m=m+delta;
    mirror=mirror-delta;
}

template<class T> class PlaneStress {
    int n_=0,groups_=0;
    bool coupled_=false;
    gpu::DeviceArray<T> support_;
    gpu::DeviceArray<Column> columns_;
    gpu::DeviceArray<Layers<T>> bands_;
    gpu::DeviceArray<Vec<T>> history_,traction_,defect_,partials_,mean_{2};
    void reduce() {
        meanDefect<<<dim3(groups_,2),threads>>>(9*n_*n_,defect_.data(),partials_.data());
        meanDefect<<<dim3(1,2),threads>>>(groups_,partials_.data(),mean_.data());
    }
public:
    void setup(Grid g,int n,bool enriched=false) {
        if(n<32) throw std::invalid_argument("wall-stress match requires n >= 32");
        n_=n;
        columns_.resizeDiscard(2*n*n);
        history_.resizeDiscard(18*n*n);
        traction_.resizeDiscard(18*n*n);
        defect_.resizeDiscard(18*n*n);
        groups_=std::min(blocks(9*n*n),256);
        partials_.resizeDiscard(2*groups_);
        gpu::DeviceArray<unsigned> count(1);
        count.fillBytes(0);
        indexColumns<<<blocks(g.count),threads>>>(g,n,columns_.data(),count.data());
        gpu::check(cudaGetLastError(),"channel stress column map");
        if(count.download()[0]!=unsigned(2*n*n))
            throw std::invalid_argument("expected three uniform solid cells and two fluid cells at each wall");
        if(enriched) {
#if __has_include(<SurfaceQueries3D.cuh>)
            bands_.resizeDiscard(2*n*n);
            count.fillBytes(0);
            partitionPlanes<<<blocks(2*n*n),threads>>>(g,n,columns_.data(),bands_.data(),count.data());
            gpu::check(cudaGetLastError(),"channel normal bands");
            if(count.download()[0]) throw std::invalid_argument("invalid channel normal band");
#else
            throw std::invalid_argument("normal bands need ArborMesh surface queries");
#endif
        }
    }
    WallProfile<T> reconstruction(Treatment mode) {
        if(mode==Treatment::None || mode==Treatment::Stress || mode==Treatment::Enriched) return {};
        return [this,mode](const Options& o,Grid g,const Boundary<T>* b,const Vec<T>* v,Vec<T>* w) {
            coupled_=mode==Treatment::NonEquilibrium;
            if(!n_) setup(g,o.grid.roots<<(o.grid.level-1),coupled_);
            int tasks=blocks(18*n_*n_);
            auto nu=scalar<T>(o.viscosity);
            if(usesProfile(mode)) {
                profile<<<tasks,threads>>>(g,n_,columns_.data(),b,v,w,nu);
            } else {
                double eps=o.kernelCells()/n_;
                if(support_.empty()) {
                    support_.resizeDiscard(g.count);
                    fluidSupport(g,eps,b,support_.data());
                }
                recover(g,eps,n_,b,support_.data(),v,w,o.probeGap);
                if(coupled_) mirror<<<tasks,threads>>>(n_,columns_.data(),b,v,w);
            }
            if(usesGradient(mode)) {
                if(coupled_) {
                    // Sample before the gradient update. Cache the same
                    // traction for this reconstruction and its next
                    // Heun stage. The near observation uses defect_
                    // only until twoStress has consumed it.
                    sampleEdges<<<tasks,threads>>>(g,n_,columns_.data(),w,nu,traction_.data(),defect_.data());
                    twoStress<<<blocks(32*18*n_*n_),threads>>>(n_,bands_.data(),nu,convert<T>(o.drive),
                                                               traction_.data(),defect_.data());
                }
                slopeDefect<<<tasks,threads>>>(g,n_,columns_.data(),w,nu,defect_.data(),
                                               coupled_ ? traction_.data() : nullptr);
                reduce();
                addSlope<<<tasks,threads>>>(n_,columns_.data(),mean_.data(),w);
            }
            gpu::check(cudaGetLastError(),"channel velocity profile");
        };
    }
    void operator()(const Options& o,WallStage<T> s) {
        correct<<<blocks(18*n_*n_),threads>>>(s,columns_.data(),n_,history_.data(),o.dt,
                                              convert<T>(o.drive),scalar<T>(o.viscosity),coupled_ ? nullptr : traction_.data(),
                                              defect_.data(),!bands_.empty());
        if(!bands_.empty() && !coupled_)
            layerStress<<<blocks(32*18*n_*n_),threads>>>(n_,bands_.data(),scalar<T>(o.viscosity),
                                                          convert<T>(o.drive),-o.dt*n_,traction_.data());
        reduce();
        impose<<<blocks(18*n_*n_),threads>>>(n_,columns_.data(),mean_.data(),traction_.data(),s.candidate,coupled_ ? -o.dt*n_ : 1.);
        gpu::check(cudaGetLastError(),"channel stress correction");
    }
};
} // namespace channel_model
