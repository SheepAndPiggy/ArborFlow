#pragma once
#include "fixture.cuh"
#include <algorithm>
#include <cmath>

namespace sharp_test::slit {
constexpr double visc=.002,strength=.05,radius=.205,tip=.75;
struct Exact {
    Point u,f;
    double pressure;
};

// A 2*pi slit ends at the right tip. The two biharmonic modes
// generate independent singular pressure and wall shear. The compact
// radial factor keeps the mode away from all other boundaries.
struct Slit {
    bool alternate=false;
    __device__ Exact sample(Point p,double amplitude=strength) const {
        double x=p.x-tip,y=p.z-.5,r=sqrt(x*x+y*y);
        double R=alternate?.18:radius,odd=alternate?-.7:1.;
        if(!(r>0. && r<R))return {};
        double theta=atan2(y,x),c=x/r,s=y/r,t=sqrt(r);
        double a=cos(.5*theta),b=sin(.5*theta),u=cos(1.5*theta),v=sin(1.5*theta);
        double f=u+3.*a+odd*(v+b);
        double fp=-1.5*(v+b)+odd*(1.5*u+.5*a);
        double fpp=-2.25*u-.75*a-odd*(2.25*v+.25*b);
        double g=6.*a+2.*odd*b,P=6.*b-2.*odd*a;
        double q=r/R,z=1.-q*q;
        double h=z*z*z*z,d=-8.*q*z*z*z/R;
        double dd=(48.*q*q*z*z-8.*z*z*z)/(R*R);
        double d3=(144.*q*z*z-192.*q*q*q*z)/(R*R*R);
        if(alternate) {
            d3=d3*z-6.*q*dd/R-6.*d/(R*R);
            dd=dd*z-4.*q*d/R-2.*h/(R*R);
            d=d*z-2.*q*h/R;
            h*=z;
        }
        double A=1.5*h+r*d;
        double vr=t*h*fp,vt=-t*A*f;
        // Polar advection, including differentiation of the unit vectors.
        double fr=(vr*(.5*h+r*d)*fp+vt*(h*fpp+A*f))/t;
        double ft=(-vr*(.75*h+3.*r*d+r*r*dd)*f+vt*(h-A)*fp)/t;
        // Combine the singular parts of grad p and -nu Laplacian u
        // analytically before evaluating the forcing.
        double w=4.*d+r*dd,dw=2.*d+5.5*r*dd+r*r*d3;
        fr=amplitude*(amplitude*fr+visc*(d*P-w*fp)/t);
        ft=amplitude*(amplitude*ft+visc*(d*g+dw*f)/t);
        return {{amplitude*(c*vr-s*vt),0.,amplitude*(s*vr+c*vt)},
                {c*fr-s*ft,0.,s*fr+c*ft},amplitude*visc*P*h/t};
    }
    __device__ Point velocity(Point x,double) const {return sample(x).u;}
    __device__ Point force(Point x,double) const {return sample(x).f;}
    __device__ Point rate(Point,double) const {return {};}
};

// Integral of r^(-1/2) (1-r^2/R^2)^4 from zero. The pressure
// gradient has no finite integral at the tip, so exclude it there.
inline double tractionIntegral(double r,bool alternate) {
    double R=alternate?.18:radius;
    r=std::clamp(r,0.,R);
    double t=r*r/(R*R);
    if(alternate)return 2.*sqrt(r)*(1.+t*(-1.+t*(10./9.+t*(-10./13.+t*(5./17.-t/21.)))));
    return 2.*sqrt(r)*(1.+t*(-4./5.+t*(6./9.+t*(-4./13.+t/17.))));
}

} // namespace sharp_test::slit
