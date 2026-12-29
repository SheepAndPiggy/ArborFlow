#pragma once
#include "three/les.cuh"

namespace sharp_test::reference {
using namespace arborflow::three;
constexpr double inner=.1871,outer=.421,nu=.0012,frequency=6.,wave=2.*pi;
constexpr double beta=1.6/inner;

// Velocity is curl(0,F(s) B(z), F(s) y(1-beta x) A(z)) times a
// time-dependent amplitude. F has a double zero at both walls. The
// normal gradient is purely tangential and changes direction on each
// wall, with angular shear zeros at sin(theta)(1-beta x)=0.
struct Potential {
    double v,x,y,xx,xy,yy,lap,lx,ly;
};

__device__ inline Potential planar(double x,double y,bool angular) {
    double s=x*x+y*y,scale=1./(outer*outer-inner*inner);
    double h=(s-inner*inner)*scale;
    double f=16.*h*h*(1.-h)*(1.-h);
    double a=32.*h*(1.-h)*(1.-2.*h)*scale;
    double b=32.*(1.-6.*h+6.*h*h)*scale*scale;
    double c=192.*(2.*h-1.)*scale*scale*scale;
    double w=angular?y*(1.-beta*x):1.,wx=angular?-beta*y:0.;
    double wy=angular?1.-beta*x:0.,wxy=angular?-beta:0.;
    double l=4.*(a+s*b),m=4.*(2.*b+s*c),q=x*wx+y*wy;
    return {f*w,2.*x*a*w+f*wx,2.*y*a*w+f*wy,
            (2.*a+4.*x*x*b)*w+4.*x*a*wx,4.*x*y*b*w+2.*a*(x*wy+y*wx)+f*wxy,
            (2.*a+4.*y*y*b)*w+4.*y*a*wy,l*w+4.*a*q,
            2.*x*m*w+l*wx+8.*x*b*q+4.*a*(wx+y*wxy),
            2.*y*m*w+l*wy+8.*y*b*q+4.*a*(wy+x*wxy)};
}

struct Solution {
    Point u,dx,dy,dz,lap,rate;
    double p;
    Point dp;
    __device__ Point force() const {return rate+dx*u.x+dy*u.y+dz*u.z-lap*nu+dp;}
};

struct Flow {
    double axial;
    __device__ Solution exact(Point p,double t) const {
        double x=p.x-.5,y=p.y-.5,s=sin(wave*p.z),c=cos(wave*p.z);
        auto g=planar(x,y,true),h=planar(x,y,false);
        double a=1.+.2*axial*c,da=-.2*axial*wave*s,dda=-.2*axial*wave*wave*c;
        double b=.17*axial*s,db=.17*axial*wave*c,ddb=-wave*wave*b,dddb=-wave*wave*db;
        double v=.012*(1.+.3*sin(frequency*t)),dv=.0036*frequency*cos(frequency*t);
        Point u{a*g.y-db*h.v,-a*g.x,b*h.x};
        Point dx{a*g.xy-db*h.x,-a*g.xx,b*h.xx};
        Point dy{a*g.yy-db*h.y,-a*g.xy,b*h.xy};
        Point dz{da*g.y-ddb*h.v,-da*g.x,db*h.x};
        Point lap{a*g.ly+dda*g.y-db*h.lap-dddb*h.v,-a*g.lx-dda*g.x,b*h.lx+ddb*h.x};
        double scale=.3+.1*sin(frequency*t);
        double pressure=scale*(x*x-y*y+.3*x-.5*y+.04*axial*c);
        Point dp{2.*x+.3,-2.*y-.5,-.04*axial*wave*s};
        return {u*v,dx*v,dy*v,dz*v,lap*v,u*dv,pressure,dp*scale};
    }
    __device__ Point velocity(Point x,double t) const {return exact(x,t).u;}
    __device__ Point force(Point x,double t) const {return exact(x,t).force();}
    __device__ Point rate(Point x,double t) const {return exact(x,t).rate;}
};
} // namespace sharp_test::reference
