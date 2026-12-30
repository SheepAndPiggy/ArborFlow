#include "momentum.cuh"

namespace arborflow::three::sharp {
namespace {
// One half step along the negative mass gradient of a weighted
// normal-jump seminorm. Only internal fluid faces contribute.
template<class T>
__global__ void liftJumps(const __grid_constant__ Space<T> s,const Field<T>* field,
                          weak::Moments<T>* moments) {
    int id=blockIdx.x,i=threadIdx.x;
    auto& m=s.domain;
    auto& f=m.mesh.faces[id];
    if(f.boundary!=Boundary::Interior)return;
    int c=m.group[f.left],r=m.other(c,id+1);
    if(r<0)return;
    auto& a=s.mass[c];
    auto& b=s.mass[r];
    const auto da=directions(a.chart,*s.frame),db=directions(b.chart,*s.frame);
    const T weight=.5/(field[c].penalty+field[r].penalty);
    Vec<T> shift{f.shift.x,f.shift.y,f.shift.z};
    weak::Sum<T> left,right;
    extern __shared__ double buf[];
    auto tmp=reinterpret_cast<weak::Term<T>*>(buf);
    for(int j=0;j<f.tiles;j++) {
        auto q=f.samples[weak::nq*j+i];
        weak::Term<T> x{},y{};
        x.x=a.chart.local(q.x);
        y.x=b.chart.local(q.x-shift);
        auto u=evaluate(field[c],x.x,da,a.cubic).u;
        auto v=evaluate(field[r],y.x,db,b.cubic).u;
        auto n=q.normal;
        y.source=n*(weight*dot(n,u-v));
        x.source=-y.source;
        x.weight(q.weight,a.cubic,a.lift);
        y.weight(q.weight,b.cubic,b.lift);
        left.template add<true>(tmp,x,a.lift);
        right.template add<true>(tmp,y,b.lift);
    }
    left.template store<false>(moments[2*id],tmp);
    right.template store<false>(moments[2*id+1],tmp);
}

__device__ double sum(double x) {
    for(int i=16;i;i/=2)x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
__device__ Dual sum(Dual x) {return {sum(x.v),sum(x.d)};}

// For either tangential component, only the chi^0 terms in q affect
// the wall slope of chi*q. The corresponding rows of L^-T map the
// mass-orthonormal coefficients to those 4 x 3 trace coefficients.
// Project the difference into that row space with reorthogonalized
// Gram-Schmidt. The normal component starts at chi^2 and is left free.
template<class T>
__global__ void restore(Space<T> s,const Vec<T>* reference,const Vec<T>* lift,Vec<T>* y) {
    int c=blockIdx.x,k=threadIdx.x,d=threadIdx.y;
    auto& a=s.mass[c];
    int i=c*nodes+k;
    T residual=k<nodes?reference[i][d]-y[i][d]:T(0.);
    T step=k<nodes?lift[i][d]:T(0.);
    if(a.lift.frame && d<2) {
        extern __shared__ double memory[];
        auto basis=reinterpret_cast<T*>(memory)+d*12*32+k;
        int rows=0;
        for(int j=0;j<nodes;j++)if(!a.lift.radialOrder(j)) {
            T q=k<nodes?a.inverse(k,j,d):T(0.);
            for(int pass=0;pass<2;pass++)for(int m=0;m<rows;m++) {
                T b=basis[32*m];
                q=q-b*sum(q*b);
            }
            q=q/root(sum(q*q));
            basis[32*rows++]=q;
            residual=residual-q*sum(residual*q);
            step=step-q*sum(step*q);
        }
    }
    // The two remainders are now in the zero-slope subspace. Bound
    // the jump update by the actual displacement on this component.
    // An already admissible input must survive even if it has jumps.
    T room=sum(residual*residual),cost=sum(step*step);
    if(value(cost)>value(room))step=value(room)>0.?step*root(room/cost):T(0.);
    if(k<nodes)y[i][d]=reference[i][d]-residual+step;
}
} // namespace

template<class T>
void Momentum<T>::fitTrace(const Vec<T>* reference,Vec<T>* y) {
    int n=s_.domain.count;
    lift_.resizeDiscard(n*nodes);
    reconstruct(s_,y,field_.data());
    moments_.fillBytes(0);
    liftJumps<<<s_.domain.mesh.faceCount,weak::nq,weak::nq*sizeof(weak::Term<T>)>>>(
        s_,field_.data(),moments_.data());
    weak::collect<T><<<n,32,32*sizeof(Vec<T>)>>>(s_,moments_.data(),lift_.data(),nullptr,0);
    restore<<<n,dim3(32,3),2*12*32*sizeof(T)>>>(s_,reference,lift_.data(),y);
    gpu::check(cudaGetLastError(),"fit tangential wall derivatives");
}
template void Momentum<double>::fitTrace(const Point*,Point*);
template void Momentum<Dual>::fitTrace(const Tangent*,Tangent*);
} // namespace arborflow::three::sharp
