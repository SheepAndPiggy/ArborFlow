#include "solver.cuh"
#include "three/warp.cuh"
#include <cmath>
#include <climits>
#include <type_traits>

namespace arborflow::three::resolved {
namespace {
// On a Pn-compatible field, the Q1 moments on a coarse face are
// exactly the restriction of the fine normal trace. Thus all endpoint
// changes in reconstructFlux vanish under the transverse P1 filter.
// Remove the quadratic Legendre mode with two exchanges per axis.
template<class T>
__global__ void __launch_bounds__(threads,8) transportKernel(int count,const Vec<T>* u,Vec<T>* out) {
    int c=warpCell(),l=cellLane();
    if(c>=count || l>=nodes)return;
    int k=c*nodes+l;
    auto q=u[k];
    for(int a=0;a<3;a++) for(int t=0;t<2;t++) {
        int d=tangential(a,t),j=coordinate(l,d),s=stride(d),lo=l-j*s;
        T other=exchange(q[a],lo+(j==0?2:0)*s);
        T second=exchange(q[a],lo+(j==1?2:1)*s);
        T curvature=j==1 ? other+second-2.*q[a] : other+q[a]-2.*second;
        q[a]=q[a]+curvature*(j==1 ? 1./6 : -1./3);
    }
    out[k]=q;
}

template<class T>
__global__ void constrain(Mesh m,const Vec<T>* input,Vec<T>* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<m.links.count*nodes)
        u[k]=m.layer(k/nodes).fixed(k%nodes) ? Vec<T>{} : input[k];
}

template<class T>
__global__ void rhs(Mesh m,const Vec<T>* u,Pressure* b,bool tangent) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<m.links.count)b[c]=negativeDivergence(m,u,c,tangent);
}

template<class T>
__global__ void correct(Mesh m,const Pressure* p,Vec<T>* u,bool tangent) {
    int c=warpCell(),l=cellLane();
    if(c>=m.links.count || l>=nodes)return;
    // All 27 nodes share the same 9 bilinear pressure-gradient traces.
    __shared__ Trace<double> lines[warpCells][9];
    auto row=lines[threadIdx.x/32];
    const auto& layer=m.layer(c);
    if(l<9 && !(l/3==1 && layer.wall && l%3==1+layer.wall))
        row[l]=gradientLine(m.links,p,c,l/3,l%3);
    __syncwarp(nodeMask);
    if(layer.fixed(l)) return;
    auto& v=u[c*nodes+l];
    for(int a=0;a<3;a++) {
        auto t=row[3*a+coordinate(l,a)];
        double g=t.eval(coordinate(l,tangential(a,0))-1.,coordinate(l,tangential(a,1))-1.)*layer.inv[a];
        if constexpr(std::is_same_v<T,double>)v[a]-=g;
        else if(tangent)v[a].d-=g;
        else v[a].v-=g;
    }
}

// Shu-Osher SSPRK(3,3). The first, second and third RHS evaluation
// times are t, t+dt and t+dt/2. Project each convex combination.
template<class T>
__global__ void update(Mesh m,const Vec<T>* base,const Vec<T>* u,const Vec<T>* rate,
                       Vec<T> body,double dt,double weight,Vec<T>* dest) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=m.links.count*nodes)return;
    if(m.layer(k/nodes).fixed(k%nodes)) {dest[k]={};return;}
    auto predicted=u[k]+(rate[k]+body)*dt;
    dest[k]=weight==1. ? predicted : base[k]*(1.-weight)+predicted*weight;
}

// Pressure part of the eliminated wall equation. The normal derivative
// of Q1 pressure times h_y/6 removes one third of the linear trace.
__device__ Point wallPressure(Mesh m,const Pressure* q,int c,int l) {
    const auto& cell=m.layer(c);
    Point v{};
    for(int a=0;a<3;a+=2) {
        auto line=gradientLine(m.links,q,c,a,coordinate(l,a));
        v[a]=-cell.h.y/6.*cell.inv[a]*line.eval(coordinate(l,tangential(a,0))-1.,
                                                 coordinate(l,tangential(a,1))-1.);
    }
    for(int k=0;k<4;k++) {
        double shape=phi(k,l%3-1.,l/9-1.);
        v.y+=shape*(cell.wall*q[c].v[index(1,k,0)]+(2.*rt3/3)*q[c].v[index(1,k,1)]);
    }
    return v;
}

template<class T>
__global__ void accumulateWall(Mesh m,const Stress<T>* stress,const Vec<T>* rate,Vec<T> drive,
                               const Pressure* q,const Pressure* dq,double timeWeight,double pressureWeight,
                               bool first,Vec<T>* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int n=m.layout.wallNodes()/2;
    if(i>=2*n)return;
    const auto& cell=m.layers[i<n ? 0 : m.layout.fineLayers()];
    int c=cell.first+i%n/9,l=node(1,1+cell.wall,i%3,i/3%3),k=nodes*c+l;
    auto v=((rate[k]+drive)*(cell.h.y/6.)-stress[k].tau.column(1)*cell.wall)*timeWeight;
    auto p=wallPressure(m,q,c,l);
    if constexpr(std::is_same_v<T,double>)v=v+p*pressureWeight;
    else {
        auto dp=wallPressure(m,dq,c,l);
        for(int a=0;a<3;a++)v[a]=v[a]+Dual(p[a],dp[a])*pressureWeight;
    }
    out[i]=first ? v : out[i]+v;
}

// The matching normal-velocity constraint also applies to its dual
// wall reactions on horizontal cell edges. All wall patches have equal area.
template<class T>
__global__ void matchWall(Mesh m,Vec<T>* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int n=m.layout.wallNodes()/2;
    if(i>=2*n)return;
    int c=m.layers[i<n ? 0 : m.layout.fineLayers()].first+i%n/9;
    for(int a=0;a<3;a+=2)if((a ? i/3 : i)%3==2) {
        int other=m.links.face(c,2*a+1).neighbor[0];
        int j=i+9*(other-c)-(a ? 6 : 2);
        T avg=(out[i][a]+out[j][a])*.5;
        out[i][a]=avg;
        out[j][a]=avg;
    }
}
}

template<class T>
void projectedTransport(Mesh m,const Vec<T>* u,Vec<T>* out) {
    int n=m.links.count;
    transportKernel<<<cellBlocks(n),threads>>>(n,u,out);
    gpu::check(cudaGetLastError(),"resolved RT1");
}
template void projectedTransport(Mesh,const Point*,Point*);
template void projectedTransport(Mesh,const Tangent*,Tangent*);

template<class T>
void Projection<T>::apply(Vec<T>* velocity) {
    conform(mesh_,velocity);
    constexpr bool dual=std::is_same_v<T,Dual>;
    if constexpr(dual) dq_.resizeDiscard(mesh_.links.count);
    for(int i=0;i<(dual ? 2 : 1);i++) {
        auto q=i ? dq_.data() : q_.data();
        int count=mesh_.links.count;
        rhs<<<blocks(count),threads>>>(mesh_,velocity,q,i!=0);
        inverse_.solve(q,q);
        correct<<<cellBlocks(count),threads>>>(mesh_,q,velocity,i!=0);
    }
    conform(mesh_,velocity);
    gpu::check(cudaGetLastError(),"channel velocity projection");
}
template<class T>
Solver<T>::Solver(Layout l,Physics<T> p)
    :grid_(l),physics_(p),projection_(mesh()),momentum_(mesh()),
     state_(nodes*l.count()),flux_(state_.size()),stage_(state_.size()),rate_(state_.size()) {
    auto valid=[](Dual x){return std::isfinite(x.v) && std::isfinite(x.d);};
    if(!(p.dt>0. && std::isfinite(p.dt) && Dual(p.nu).v>0. && Dual(p.cw).v>=0. &&
         valid(p.nu) && valid(p.cw) && valid(p.drive.x) && valid(p.drive.y) && valid(p.drive.z)))
        throw std::invalid_argument("invalid channel coefficients");
}
template<class T>
void Solver<T>::initialize(const Vec<T>* initial) {
    if(!initial)throw std::invalid_argument("missing initial velocities");
    auto m=mesh();
    constrain<<<blocks(int(state_.size())),threads>>>(m,initial,state_.data());
    projection_.apply(state_.data());
    projectedTransport(m,state_.data(),flux_.data());
    step_=0;
    hasImpulse_=true;
}
template<class T>
void Solver<T>::restore(std::span<const Vec<T>> state,int completed) {
    if(completed<=0 || state.size()!=state_.size())throw std::invalid_argument("invalid restart state");
    gpu::check(cudaMemcpyAsync(state_.data(),state.data(),state.size_bytes(),cudaMemcpyDeviceToDevice),
               "restore projected velocity");
    projectedTransport(mesh(),state_.data(),flux_.data());
    step_=completed;
    hasImpulse_=false;
}
template<class T>
void Solver<T>::advance(int steps,std::span<Vec<T>> wallImpulse) {
    if(step_<0 || steps<0 || steps>INT_MAX-step_)throw std::invalid_argument("invalid channel step range");
    auto m=mesh();
    auto p=physics_;
    int n=m.layout.wallNodes();
    if(!wallImpulse.empty()) {
        if(wallImpulse.size()!=std::size_t(n))throw std::invalid_argument("invalid wall impulse size");
        if(!steps)gpu::check(cudaMemsetAsync(wallImpulse.data(),0,wallImpulse.size_bytes()),"clear wall impulse");
    }
    for(int i=0;i<steps;i++,step_++) {
        for(int s=0;s<3;s++) {
            auto u=s ? stage_.data() : state_.data();
            auto dest=s==2 ? state_.data() : stage_.data();
            momentum_.evaluate(u,flux_.data(),p.nu,p.cw,rate_.data());
            if(p.source) p.source(m,time()+(s==1 ? p.dt : s==2 ? .5*p.dt : 0.),rate_.data());
            double w=s==0 ? 1. : s==1 ? .25 : 2./3;
            update<<<blocks(int(state_.size())),threads>>>(m,state_.data(),u,rate_.data(),p.drive,p.dt,w,dest);
            projection_.apply(dest);
            if(!wallImpulse.empty()) {
                // The pressure impulse already contains w*dt, unlike the rates.
                double b=s==2 ? 2./3 : 1./6;
                accumulateWall<<<blocks(n),threads>>>(m,momentum_.stress(),rate_.data(),p.drive,
                    projection_.impulse(),projection_.derivative(),b*p.dt,b/w,i==0 && s==0,wallImpulse.data());
                gpu::check(cudaGetLastError(),"integrate plate traction");
            }
            projectedTransport(m,dest,flux_.data());
        }
    }
    if(steps)hasImpulse_=true;
    if(steps && !wallImpulse.empty()) {
        matchWall<<<blocks(n),threads>>>(m,wallImpulse.data());
        gpu::check(cudaGetLastError(),"resolved wall impulse");
    }
}
template class Projection<double>;
template class Projection<Dual>;
template class Solver<double>;
template class Solver<Dual>;
} // namespace arborflow::three::resolved
