#pragma once
#include "grid.cuh"
#include "three/mixed.cuh"

namespace arborflow::three::resolved::lines {
struct Matrix {
    double a,b,c,d;
    __device__ Matrix transpose() const {return {a,c,b,d};}
    __device__ double get(int i,int j) const {return i ? (j ? d : c) : (j ? b : a);}
};
__device__ inline Matrix operator+(Matrix a,Matrix b) {
    return {a.a+b.a,a.b+b.b,a.c+b.c,a.d+b.d};
}
__device__ inline Matrix operator*(Matrix a,double t) {
    return {a.a*t,a.b*t,a.c*t,a.d*t};
}
__device__ inline Matrix operator*(Matrix a,Matrix b) {
    return {a.a*b.a+a.b*b.c,a.a*b.b+a.b*b.d,
            a.c*b.a+a.d*b.c,a.c*b.b+a.d*b.d};
}
__device__ inline Matrix outer(double a,double b,double x,double y) {
    return {a*x,a*y,b*x,b*y};
}
__device__ inline Matrix square(double a,double b) {return outer(a,b,a,b);}

struct Rotation {
    double cosine,sine,lambda[2];  // real eigenbasis after rephasing odd modes by i
    __device__ Matrix basis() const {return {cosine,-sine,sine,cosine};}
};
struct Wave {
    Rotation rotation;
    double cosine,sine;  // half-cell phase
    Matrix map;          // one alias of the coarse-to-fine Q1 trace
};

// Symbol per direction in units of 1/h^2:
// [ 6(1-cos θ), 4i√3 sin θ ; -4i√3 sin θ, 16+8 cos θ ].
// Handle constant and Nyquist modes exactly.
__device__ inline Rotation modes(int k,int n) {
    if(!k) return {1.,0.,{0.,24.}};
    if(2*k==n) return {1.,0.,{12.,8.}};
    double s,c;
    sincospi(2.*k/n,&s,&c);
    double a=6*(1-c),b=-4*rt3*s,d=16+8*c;
    double u,v;
    sincos(.5*atan2(-2*b,d-a),&v,&u);
    return {u,v,{a+b*v/u,d-b*v/u}};
}
__device__ inline Wave wave(int k,int n,bool fine) {
    Wave x{};
    x.rotation=modes(k,n);
    sincospi(double(k)/n,&x.sine,&x.cosine);
    if(fine) {
        // Centered Fourier coefficients. Fine wavenumber k and its
        // partner k+n/2 receive the two halves of a coarse polynomial.
        Matrix p{x.cosine, .5*rt3*x.sine,0.,.5*x.cosine};
        if(k>=n/2) p=p*(-1.);
        x.map=x.rotation.basis().transpose()*p*modes(k%(n/2),n/2).basis();
    }
    return x;
}

struct Factor {
    Matrix inverse, gain; // gain = -inverse * upper block
};
struct End {
    double x,y,compliance; // last pivot inverse times trace vector, and its energy
};
struct Family {
    int nx,nz,count,firstLayer;
    const Layer* layers;
    bool fine;
    Wave *x,*z;
    Factor* factors;
    End* end;
    __host__ __device__ int plane() const {return nx*nz;}
    __host__ __device__ int lines() const {return 8*plane();}
    __device__ double height(int j) const {return layers[firstLayer+j].h.y;}
};

// Orthogonal normal continuity combines both endpoint masses.
// The two normal rows of the local gradient are added before
// forming the face Gram. Heights therefore enter through their sum.
__device__ inline Matrix matching(Matrix& diag,int s,double h,double other) {
    double a=-6.*s,b=-4.*rt3,scale=1./(6*(h+other));
    diag=diag+square(a,b)*scale;
    return outer(a,b,-a,b)*scale;
}

// Condense a horizontal eigenmode from wall (fine) or symmetry plane
// (coarse) to the interface. y modes use the physical +y orientation
// of the lower half. The mirror parity accounts for the upper half.
__device__ inline void factor(Family f,double hf,int k,unsigned* error) {
    int wave=k%f.plane(),t=k/f.plane();
    auto& base=f.layers[f.firstLayer];
    double l=f.x[wave%f.nx].rotation.lambda[t&1]*base.inv.x*base.inv.x+
             f.z[wave/f.nx].rotation.lambda[(t>>1)&1]*base.inv.z*base.inv.z;
    int s=f.fine ? 1 : -1;
    double x=f.fine ? -6./hf : 1.;
    double y=f.fine ? -4.*rt3/hf : -2.*rt3/3.;
    Matrix update{};
    for(int j=0;j<f.count;j++) {
        double h=f.height(j);
        Matrix a{h*l,0,0,h*l+8./h},upper{};
        if(j) matching(a,-s,h,f.height(j-1));
        else if(f.fine) {
            // Strong no slip eliminates the tangential endpoint mass.
            a=a+square(1.,-rt3)*(-h*l/6.);
        } else {
            auto opposite=matching(a,1,h,h);
            double parity=t<4 ? 1. : -1.;
            a=a+opposite*Matrix{parity,0.,0.,-parity};
        }
        if(j+1<f.count) upper=matching(a,s,h,f.height(j+1));
        else if(f.fine) a=a+square(-6.,-4.*rt3)*(1./(6*h));
        else {
            // Coarse Q1 modes are represented exactly by their
            // four restrictions. Fine-only modes are handled below.
            a=a+square(1.,-2.*rt3/3.)*(6./(hf+h));
        }
        a=a+update;
        double det=a.a*a.d-a.b*a.c;
        if(!(a.a>0 && det>0 && isfinite(det))) {atomicOr(error,1u);return;}
        Matrix inv=Matrix{a.d,-a.b,-a.c,a.a}*(1./det);
        Matrix gain=inv*upper*(-1.);
        f.factors[j*f.lines()+k]={inv,gain};
        update=upper.transpose()*gain;
        if(j+1==f.count) {
            double u=inv.a*x+inv.b*y,v=inv.c*x+inv.d*y;
            double compliance=x*u+y*v;
            if(!f.fine) {
                double b=hf/(hf+h);
                compliance=b*(h/6.+b*compliance);
                u*=b; v*=b;
            }
            f.end[k]={u,v,compliance};
        }
    }
}

// Map one coarse wave to 4 fine wave aliases, each with 4 eigenmodes.
struct Transfer {
    int fine;
    double p[4];
};
__device__ inline Transfer transfer(Family f,int wave,int parity,int j) {
    int k=wave%(f.nx/2)+((j>>2)&1)*(f.nx/2);
    int l=wave/(f.nx/2)+(j>>3)*(f.nz/2);
    auto x=f.x[k].map,z=f.z[l].map;
    Transfer r;
    r.fine=k+f.nx*l+(parity*4+(j&3))*f.plane();
    for(int i=0;i<4;i++) r.p[i]=x.get(j&1,i&1)*z.get((j>>1)&1,i>>1);
    return r;
}
struct Inverse { double v[4][4]; };

// T = coarse trace compliance, S = fine lift compliance.
// With b=hf/(hf+hc), the conforming interface block replaces
// T by K=hc*b/6 + b^2*T. The first term removes the fine Gram
// restricted to the common space, retaining the fine complement.
// The system is K^-1 - P^T S P. At zero frequency and
// even parity the first trace is the additive pressure gauge.
__device__ inline Inverse interfaceInverse(Family f,Family c,int wave,int parity,unsigned* error) {
    double a[4][4]{};
    for(int i=0;i<4;i++) a[i][i]=1./c.end[wave+(4*parity+i)*c.plane()].compliance;
    for(int j=0;j<16;j++) {
        auto r=transfer(f,wave,parity,j);
        double s=f.end[r.fine].compliance;
        for(int i=0;i<4;i++) for(int l=0;l<4;l++) a[i][l]-=r.p[i]*s*r.p[l];
    }
    bool pin=!wave && !parity;
    Inverse inv{};
    for(int i=int(pin);i<4;i++) inv.v[i][i]=1.;
    for(int k=int(pin);k<4;k++) {
        if(!(a[k][k]>0 && isfinite(a[k][k]))) {atomicOr(error,2u); return {};}
        double scale=1./a[k][k];
        for(int j=0;j<4;j++) { a[k][j]*=scale; inv.v[k][j]*=scale; }
        for(int i=int(pin);i<4;i++) if(i!=k) {
            double q=a[i][k];
            for(int j=0;j<4;j++) {
                a[i][j]-=q*a[k][j];
                inv.v[i][j]-=q*inv.v[k][j];
            }
        }
    }
    return inv;
}
} // namespace arborflow::three::resolved::lines
