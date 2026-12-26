#include "momentum.cuh"
#include "mortar.cuh"

namespace diffibm::three {
namespace {
template<class T>
__device__ Vec<T> derivative(Grid g,const Vec<T>* u,const Vec<T>* lifts,int k,int axis) {
    int c=k/nodes,l=k%nodes, i=coordinate(l,axis);
    Vec<T> grad{};
    for(int j=0;j<3;j++) grad=grad+u[k+(j-i)*stride(axis)]*deriv(i,j);
    if(i!=1) {
        int f=2*axis+i/2,t=faceIndex(l,axis);
        auto& side=g.face(c,f);
        auto jump=side.piece==-1 ? u[faceNode(side.neighbor[0],f^1,t)]-u[k]
                                 : lifts[liftId(side,t)];
        grad=grad+jump*(0.5*(i-1)/weight(i));
    }
    return grad*(1/g.cells[c].h);
}

template<class T>
__global__ void stresses(Grid grid,const Vec<T>* u,const Vec<T>* lifts,
                         const T* fluid,T nu,T cw,Stress<T>* stress) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=grid.count*nodes) return;
    Gradient<T> g;
    for(int axis=0;axis<3;axis++) g.col[axis]=derivative(grid,u,lifts,k,axis);
    auto s=strain(g);
    T ss=s.square();
    T eddy=wale(g,ss,grid.cells[k/nodes].h,cw);
    if(fluid) eddy=eddy*fluid[k];
    T div=0;
    for(int a=0;a<3;a++) {
        int i=coordinate(k%nodes,a);
        for(int j=0;j<3;j++) div=div+u[k+(j-i)*stride(a)][a]*deriv(i,j);
    }
    // div contains the reference h, cancelling the h/(p+1) factor.
    T gradDiv=div*safeSqrt(dot(u[k],u[k])+1e-24)*(stabilization/3);
    stress[k]={s.scaled(2*(nu+eddy)),eddy,ss,gradDiv};
}

// Symmetric advective split plus the divergence of the full symmetric
// molecular and SGS stress. The BR1 gradient has the adjoint face lift.
template<class T>
__global__ void residual(Grid g,const Vec<T>* u,const Vec<T>* flow,const Stress<T>* stress,
                         T nu,const Vec<T>* lifts,Vec<T>* rate) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    int c=k/nodes,l=k%nodes;
    double h=g.cells[c].h;
    Vec<T> sum{};
    for(int a=0;a<3;a++) {
        int i=coordinate(l,a);
        T m=flow[k][a];
        for(int j=0;j<3;j++) {
            int p=k+(j-i)*stride(a);
            T adv=flow[p][a];
            auto x=stress[p].tau.column(a)-(u[p]*(m+adv)+u[k]*adv)*0.5;
            sum=sum+x*deriv(i,j);
            sum[a]=sum[a]-stress[p].gradDiv*(weight(j)*deriv(j,i)/weight(i));
        }
        if(i==1) continue;
        int f=2*a+i/2,t=faceIndex(l,a);
        auto& face=g.face(c,f);
        Vec<T> sat;
        if(face.piece==-1) {
            int p=faceNode(face.neighbor[0],f^1,t);
            auto jump=u[k]-u[p];
            auto delta=stress[p].tau.column(a)-stress[k].tau.column(a);
            T penalty=(nu+0.5*(stress[k].eddy+stress[p].eddy))*(6/h);
            sat=(delta+jump*m)*(0.5*(i-1))-jump*(0.5*safeSqrt(m*m+1e-28)+penalty);
            sat[a]=sat[a]-jump[a]*normalPenalty(u[k],u[p]);
        } else {
            sat=lifts[liftId(face,t)];
        }
        sum=sum+sat*(1./weight(i));
    }
    rate[k]=sum*(1./h);
}
}

template<class T>
const Stress<T>* Momentum<T>::evaluateStress(Grid g,const Vec<T>* u,const T* fluid,T viscosity,T cw) {
    stress_.resizeDiscard(nodes*g.count);
    lifts_.resizeDiscard(size_t(mortarSize)*g.mortarCount);
    mortarJumps(g,u,lifts_.data());
    stresses<<<blocks(nodes*g.count),threads>>>(g,u,lifts_.data(),fluid,viscosity,cw,stress_.data());
    gpu::check(cudaGetLastError(),"WALE strain and stress");
    return stress_.data();
}

template<class T>
void Momentum<T>::evaluate(Grid g,const Vec<T>* u,const Vec<T>* flow,const T* fluid,
                           T viscosity,T cw,Vec<T>* rate) {
    evaluateStress(g,u,fluid,viscosity,cw);
    mortarRates(g,u,flow,stress_.data(),viscosity,lifts_.data());
    residual<<<blocks(nodes*g.count),threads>>>(g,u,flow,stress_.data(),viscosity,lifts_.data(),rate);
    gpu::check(cudaGetLastError(),"octree momentum");
}
template class Momentum<double>;
template class Momentum<Dual>;
} // namespace diffibm::three
