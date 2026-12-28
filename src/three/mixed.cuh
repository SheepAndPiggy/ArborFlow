#pragma once
#include "basis.cuh"

namespace arborflow::three {
constexpr double rt3=1.7320508075688772935;
constexpr int modes=8;
// Q1 in the orthonormal basis (1,sqrt(3)*xi)^3 on [-1,1]^3,
// xi is -1,0,1 at the Q2 abscissas. Pressure stores the impulse dt*p.
struct Pressure {
    double v[modes];
};
__host__ __device__ constexpr int index(int axis,int mode,int normal) {
    return (normal<<axis) | ((mode&1)<<tangential(axis,0)) | ((mode>>1)<<tangential(axis,1));
}
__host__ __device__ constexpr double phi(int k, double xi, double eta) {
    return (k&1 ? rt3*xi : 1.)*(k&2 ? rt3*eta : 1.);
}
template<class T> struct Trace {
    T v[4];
    __device__ T eval(double x, double y) const {
        return v[0]+v[1]*(rt3*x)+v[2]*(rt3*y)+v[3]*(3*x*y);
    }
    __device__ void add(const Trace& b, double scale=1) {
        for(int k=0;k<4;k++) v[k]=v[k]+b.v[k]*scale;
    }
};

// Restriction of a parent Q1 polynomial to one quadrant in modal coordinates.
// The transpose pushes a test integral on that quadrant back to the parent.
template<class T>
__device__ inline Trace<T> childTrace(Trace<T> p,int q) {
    double a=(q&1 ? 0.5 : -0.5)*rt3, b=(q&2 ? 0.5 : -0.5)*rt3;
    return {{p.v[0]+p.v[1]*a+p.v[2]*b+p.v[3]*(a*b),
             (p.v[1]+p.v[3]*b)*0.5,(p.v[2]+p.v[3]*a)*0.5,p.v[3]*0.25}};
}
template<class T>
__device__ inline Trace<T> childTranspose(Trace<T> p,int q) {
    double a=(q&1 ? 0.5 : -0.5)*rt3, b=(q&2 ? 0.5 : -0.5)*rt3;
    return {{p.v[0],p.v[0]*a+p.v[1]*0.5,p.v[0]*b+p.v[2]*0.5,
             p.v[0]*(a*b)+p.v[1]*(0.5*b)+p.v[2]*(0.5*a)+p.v[3]*0.25}};
}

__device__ inline Trace<double> pressureTrace(const Pressure& p,int axis,double sign) {
    Trace<double> result;
    for(int t=0;t<4;t++)
        result.v[t]=p.v[index(axis,t,0)]+(rt3*sign)*p.v[index(axis,t,1)];
    return result;
}

// Gradient times h. On a 2:1 interface pressure is taken from the coarse
// side and normal velocity from the fine side. Matching faces are central.
__device__ inline Trace<double> gradientLine(Grid grid, const Pressure* p, int c, int axis, int l) {
    Trace<double> g;
    for(int m=0;m<4;m++) g.v[m]=2*rt3*p[c].v[index(axis,m,1)];
    if(l==1) return g;
    int s=l-1;
    const auto& f=grid.face(c,2*axis+l/2);
    if(f.piece==4) return g;
    auto local=pressureTrace(p[c],axis,s);
    auto other=pressureTrace(p[f.neighbor[0]],axis,-s);
    if(f.piece>=0) other=childTrace(other,f.piece);
    for(int m=0;m<4;m++) g.v[m]+=s*(f.piece==-1 ? 3 : 6)*(other.v[m]-local.v[m]);
    return g;
}

__device__ inline Point gradient(Grid grid, const Pressure* p, int c, int k) {
    Point g;
    for(int axis=0;axis<3;axis++) {
        auto line=gradientLine(grid,p,c,axis,coordinate(k,axis));
        double i=coordinate(k,tangential(axis,0))-1., j=coordinate(k,tangential(axis,1))-1.;
        g[axis]=line.eval(i,j)/grid.cells[c].h;
    }
    return g;
}

template<class T>
__device__ inline Trace<T> plane(const Vec<T>* u, int c, int axis, int l) {
    // Apply the tensor product of [1,4,1]/6 and sqrt(3)[-1,0,1]/6
    // without forming the nine products for each of the four moments.
    T sum[3],delta[3];
    for(int j=0;j<3;j++) {
        T a=u[nodes*c+node(axis,l,0,j)][axis];
        T b=u[nodes*c+node(axis,l,1,j)][axis];
        T d=u[nodes*c+node(axis,l,2,j)][axis];
        sum[j]=a+4*b+d;
        delta[j]=d-a;
    }
    return {{(sum[0]+4*sum[1]+sum[2])*(1./36),(delta[0]+4*delta[1]+delta[2])*(rt3/36),
             (sum[2]-sum[0])*(rt3/36),(delta[2]-delta[0])*(1./12)}};
}
template<class T>
__device__ inline Trace<T> normalTrace(Grid grid, const Vec<T>* u, int c, int axis, int side) {
    const auto& f=grid.face(c,2*axis+side);
    if(f.piece==4) {
        Trace<T> coarse{};
        for(int q=0;q<4;q++) {
            auto small=plane(u,f.neighbor[q],axis,2-2*side);
            coarse.add(childTranspose(small,q),0.25);
        }
        return coarse;
    }
    auto face=plane(u,c,axis,side*2);
    if(f.piece<0) {
        auto other=plane(u,f.neighbor[0],axis,2-2*side);
        for(int m=0;m<4;m++) face.v[m]=(face.v[m]+other.v[m])*0.5;
    }
    return face;
}
template<class T>
__device__ inline Trace<T> meanTrace(const Vec<T>* u, int c, int axis) {
    Trace<T> p{};
    for(int l=0;l<3;l++) p.add(plane(u,c,axis,l),weight(l));
    return p;
}

// B=G^T M, hence the negative weak divergence, including h^2.
template<class T>
__device__ inline Pressure divergence(Grid grid, const Vec<T>* u, int c, bool derivative=false) {
    Pressure b{};
    double h=grid.cells[c].h;
    for(int a=0;a<3;a++) {
        auto lo=normalTrace(grid,u,c,a,0), hi=normalTrace(grid,u,c,a,1);
        auto mid=meanTrace(u,c,a);
        for(int m=0;m<4;m++) {
            auto f=lo.v[m]-hi.v[m];
            auto d=2*mid.v[m]-lo.v[m]-hi.v[m];
            b.v[index(a,m,0)]+=h*h*(derivative ? tangent(f) : value(f));
            b.v[index(a,m,1)]+=h*h*rt3*(derivative ? tangent(d) : value(d));
        }
    }
    return b;
}

template<class T>
void reconstructFlux(Grid grid, const Vec<T>* velocity, Vec<T>* flux);
template<class T>
void pressureField(Grid g,const Pressure* p,const Pressure* dp,double dt,T* out);
void applyMixed(Grid grid,const Pressure* p,const double* w,Point* u,Pressure* b);
} // namespace arborflow::three
