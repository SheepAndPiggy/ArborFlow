#include "solver.cuh"
#include "three/mortar.cuh"
#include "three/wall_normal.cuh"
#include <algorithm>
#include <cmath>

namespace arborflow::three::resolved {
namespace {
// BR1 lifting with central traces, physical gradients and homogeneous
// Dirichlet boundary nodes. Only normal coordinates are stretched.
template<class T>
__global__ void strainField(Mesh mesh,const Vec<T>* u,const Vec<T>* lifts,T nu,T cw,Stress<T>* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*mesh.links.count) return;
    int c=k/nodes,l=k%nodes;
    const auto& cell=mesh.layer(c);
    Gradient<T> grad;
    T div=0.;
    for(int a=0;a<3;a++) {
        int i=coordinate(l,a);
        Vec<T> v{};
        for(int j=0;j<3;j++) v=v+u[k+(j-i)*stride(a)]*deriv(i,j);
        if(a==1 && cell.wall && mesh.layout.cubicNormal) {
            T slope=0.;
            for(int j=0;j<3;j++)slope=slope+u[k+(j-i)*stride(a)].y*deriv(1+cell.wall,j);
            v.y=v.y-WallNormalLine::bubbleSlope(i)*slope;
        }
        div=div+v[a]*cell.inv[a];
        if(i!=1) {
            int f=2*a+i/2,t=faceIndex(l,a);
            auto& face=mesh.links.face(c,f);
            if(face.piece!=plate) {
                auto jump=face.piece<0 ? u[faceNode(face.neighbor[0],f^1,t)]-u[k] :
                                         lifts[liftId(face,t)];
                v=v+jump*(3.*(i-1));
            }
        }
        grad.col[a]=v*cell.inv[a];
    }
    auto s=strain(grad);
    T ss=s.square();
    // At the exact stationary wall there are no velocity fluctuations.
    // Weak incompressibility alone does not force the discrete normal
    // derivative to vanish, so do not infer a finite wall SGS traction.
    T eddy=cell.fixed(l) ? T(0.) : wale(grad,ss,cell.filter,cw);
    double length=fmin(cell.h.y,fmin(cell.h.x,cell.h.z));
    T penalty=div*safeSqrt(dot(u[k],u[k])+1.e-24)*(length*stabilization/3.);
    out[k]={s.scaled(2.*(nu+eddy)),eddy,ss,penalty};
}

// Retain the *unconstrained* rates on the plates for the discrete
// momentum budget. The update eliminates these equations afterwards.
template<class T>
__global__ void acceleration(Mesh mesh,const Vec<T>* u,const Vec<T>* flow,const Stress<T>* stress,
                             T nu,const Vec<T>* lifts,Vec<T>* rate) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*mesh.links.count) return;
    int c=k/nodes,l=k%nodes;
    const auto& layer=mesh.layer(c);
    Vec<T> sum{};
    for(int a=0;a<3;a++) {
        int i=coordinate(l,a);
        T m=flow[k][a];
        T dm=0.;
        Vec<T> r{};
        for(int j=0;j<3;j++) {
            int p=k+(j-i)*stride(a);
            T adv=flow[p][a];
            // Split divergence, advective and mass-residual forms.
            auto x=stress[p].tau.column(a)-u[p]*(.5*(m+adv));
            x[a]=x[a]+stress[p].gradDiv;
            r=r+x*deriv(i,j);
            dm=dm+adv*deriv(i,j);
        }
        r=r-u[k]*(.5*dm);
        if(i!=1) {
            r[a]=r[a]-stress[k].gradDiv*(6.*(i-1));
            int f=2*a+i/2,t=faceIndex(l,a);
            auto& face=mesh.links.face(c,f);
            Vec<T> sat{};
            if(face.piece<0) {
                int neighbor=face.neighbor[0],p=faceNode(neighbor,f^1,t);
                double scale=6.*(a==1 ? fmax(layer.inv.y,mesh.layer(neighbor).inv.y) : layer.inv[a]);
                auto jump=u[k]-u[p];
                auto delta=stress[p].tau.column(a)-stress[k].tau.column(a);
                T penalty=(nu+.5*(stress[k].eddy+stress[p].eddy))*scale;
                // Pn sets the matching normal jump to zero. Split
                // faces still use the full stabilization in mortarRates.
                sat=(delta+jump*m)*(.5*(i-1))-jump*(.5*upwindSpeed(m,T(0.),false)+penalty);
            } else if(face.piece!=plate) sat=lifts[liftId(face,t)];
            r=r+sat*6.;
        }
        sum=sum+r*layer.inv[a];
    }
    if(layer.wall && mesh.layout.cubicNormal) {
        int i=coordinate(l,1);
        T v[3],m[3],tau[3];
        for(int j=0;j<3;j++) {
            int p=k+(j-i)*stride(1);
            v[j]=u[p].y;
            m[j]=flow[p].y;
            tau[j]=stress[p].tau.yy+stress[p].gradDiv;
        }
        WallNormalLine line{1+layer.wall};
        sum.y=sum.y+layer.inv.y*line.rateCorrection(i,v,m,tau);
    }
    rate[k]=sum;
}
}

template<class T>
Momentum<T>::Momentum(Mesh m) : m_(m),lifts_(mortarSize*m.links.mortarCount),stress_(nodes*m.links.count) {
    auto l=m.layout;
    int f=l.fineLayers();
    double r=std::log(l.ratio);
    double last=l.band*l.outerHeight()*(r==0 ? 1./f : std::expm1(-r)/std::expm1(-r*f));
    penaltyScale_=6./std::min(last,l.outerHeight());
}
template<class T>
const Stress<T>* Momentum<T>::evaluateStress(const Vec<T>* u,T nu,T cw) {
    mortarJumps(m_.links,u,lifts_.data());
    strainField<<<blocks(nodes*m_.links.count),threads>>>(m_,u,lifts_.data(),nu,cw,stress_.data());
    gpu::check(cudaGetLastError(),"resolved velocity gradient");
    return stress();
}
template<class T>
void Momentum<T>::evaluate(const Vec<T>* u,const Vec<T>* flow,T nu,T cw,Vec<T>* rate) {
    auto s=evaluateStress(u,nu,cw);
    mortarRates(m_.links,u,flow,s,nu,lifts_.data(),false,penaltyScale_);
    acceleration<<<blocks(nodes*m_.links.count),threads>>>(m_,u,flow,s,nu,lifts_.data(),rate);
    gpu::check(cudaGetLastError(),"resolved momentum");
}
template class Momentum<double>;
template class Momentum<Dual>;
} // namespace arborflow::three::resolved
