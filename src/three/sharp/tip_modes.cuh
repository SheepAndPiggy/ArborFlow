#pragma once
#include "field.cuh"
#include <cfloat>

namespace arborflow::three::sharp {

constexpr int tipCount=4;
template<class T> struct TipVector {
    T v[tipCount];
    __host__ __device__ T& operator[](int i){return v[i];}
    __host__ __device__ const T& operator[](int i) const {return v[i];}
};

// Leading Stokes modes of a no-slip slit, localized in the transverse
// plane. Components are in the plate frame (chord, span, normal).
template<class T> struct TipMode {
    Sample<T> velocity;
    T pressure;             // for unit viscosity
    Vec<T> pressureGradient;
    Vec<T> regular;         // grad pressure - Laplacian velocity
};

template<class T> struct Tip {
    T end,level,radius;
    int direction;          // +1 at the high chord end, -1 at the low end
    const T* plane=nullptr; // borrowed device cut in a rezoned frame
    __device__ T height() const {return plane?*plane:level;}

    __device__ bool sample(Vec<T> X,TipMode<T> (&m)[tipCount],int side=0) const {
        T x=double(direction)*(X.x-end),y=X.z-height();
        if(side)y=0.; // explicit, one-sided evaluation on the physical plate
        T rr=x*x+y*y;
        if(!(value(rr)>0. && value(rr)<value(radius*radius)))return false;
        T r=root(rr),t=root(r),c=x/r,s=y/r;
        // Stable half angles on the slit plane. Do not evaluate by
        // subtracting nearly equal numbers at either end of the axis.
        T a,b;
        if(value(x)>=0.) {
            a=root(.5*(1.+c));b=.5*s/a;
        } else {
            b=(side<0 || value(y)<0.?-1.:1.)*root(.5*(1.-c));a=.5*s/b;
        }
        Vec<T> radial{double(direction)*c,0.,s},angular{-double(direction)*s,0.,c};
        T q=rr/(radius*radius),z=1.-q,h=z*z*z*z;
        T dh=-8.*q*z*z*z,ddh=48.*q*q*z*z-8.*q*z*z*z;
        T dddh=144.*q*q*z*z-192.*q*q*q*z;
        for(int i=0;i<tipCount;i++) {
            if(i==2) {
                // A second radial order permits a regular change of
                // amplitude without prescribing the cutoff of the flow.
                dddh=q*(6.*dh+6.*ddh+dddh);
                ddh=q*(2.*h+4.*dh+ddh);
                dh=q*(2.*h+dh);
                h=q*h;
            }
            T A=1.5*h+dh;
            // Streamfunctions r^(3/2) h(r) f(theta), f=4 a^3 or 4 b a^2.
            bool odd=i%2;
            T f=4.*a*a*(odd?b:a),fp=odd?2.*a*(a*a-2.*b*b):-6.*a*a*b;
            T g=odd?2.*b:6.*a,P=odd?-2.*a:6.*b;
            T fpp=g-2.25*f;
            auto& v=m[i];
            v.velocity.u=radial*(t*h*fp)-angular*(t*A*f);
            auto dr=radial*((.5*h+dh)*fp/t)-angular*((.75*h+3.*dh+ddh)*f/t);
            auto ds=radial*((h*fpp+A*f)/t)+angular*((h-A)*fp/t);
            for(int j=0;j<3;j++)v.velocity.grad.col[j]=dr*radial[j]+ds*angular[j];
            v.pressure=P*h/t;
            v.pressureGradient=(radial*((dh-.5*h)*P)+angular*(.5*h*g))*(1./(r*t));
            // Cancel the r^(-3/2) terms analytically. Every remaining
            // radial derivative carries a factor r^2 or higher.
            T R=dh*P-(4.*dh+ddh)*fp;
            T S=dh*g+(2.*dh+5.5*ddh+dddh)*f;
            v.regular=(radial*R+angular*S)*(1./(r*t));
        }
        return true;
    }

    // Integral from 0 to r along a wall generator of h/sqrt(r).
    __device__ T primitive(T r,int order) const {
        // A vertex on the tip can acquire a tiny positive projected
        // distance on an inclined plate. Its material distance is zero.
        if(value(r)<=32.*DBL_EPSILON*(1.+fabs(value(end))))return T(0.);
        if(value(r)>value(radius))r=radius;
        T q=r*r/(radius*radius);
        if(order)return 2.*root(r)*q*(.2+q*(-4./9.+q*(6./13.+q*(-4./17.+q/21.))));
        return 2.*root(r)*(1.+q*(-4./5.+q*(6./9.+q*(-4./13.+q/17.))));
    }

    // The even velocity modes give odd pressures. For the other two
    // pressures the angular integral is -8. The support is a complete
    // disk in the transverse domain, excluding a zero-measure slit.
    __device__ T meanPressure(const TipVector<T>& p,double section) const {
        T mean=0.;
        for(int i=0;i<2;i++) {
            double k=3.+4.*i;
            double m=1./k-4./(k+4.)+6./(k+8.)-4./(k+12.)+1./(k+16.);
            mean=mean-16.*m*p[2*i+1];
        }
        return mean*radius*root(radius)/section;
    }
};
} // namespace arborflow::three::sharp
