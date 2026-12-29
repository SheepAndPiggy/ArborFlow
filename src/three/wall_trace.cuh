#pragma once
#include "pressure_trace.cuh"
#include "sample.cuh"
#include <math_constants.h>

namespace arborflow::three::wall_trace {
template<class T>
__device__ bool finite(T x) { return isfinite(value(x)) && isfinite(tangent(x)); }

// A cubic in s=d/(1+H*d) is a polynomial in d divided by (1+H*d)^3.
// Reuse the distance stencil on its numerator. At the wall ds/dd=1.
template<class T>
__device__ T radialFactor(T curvature,double distance) {
    T q=1.+curvature*distance;
    return q*q*q;
}

// Equally spaced, fluid-side samples of nu*(u_t-wall_t)/distance.
// On an extruded stationary wall the coefficient of d in this ratio
// is (G + curvature*tau)/2, with G = d_s p - tangential body force
// and d_s tangent = curvature * normal. Eliminate d^2 and d^3.
// Pass kinematic stress, acceleration and inverse length consistently.
template<class T>
__device__ T momentumShear(T first,T middle,T last,double d,double h,T G,T curvature) {
    double b=d+h,c=d+2*h;
    // A vector orthogonal to the samples of d^2 and d^3.
    double w0=b*b*c*c,w1=-2.*d*d*c*c,w2=d*d*b*b;
    double r=w0*d+w1*b+w2*c;
    T scale=(w0+w1+w2)+.5*curvature*r;
    if(fabs(value(scale))<=1.e-10*(fabs(w0)+fabs(w1)+fabs(w2))) return T(CUDART_NAN);
    return (w0*first+w1*middle+w2*last-.5*G*r)/scale;
}

// Cubic Hermite extension to the wall. In t=d/h, fix the linear
// coefficient at h*dp/dn. The second divided difference and the first
// forward difference then determine the quadratic and cubic terms.
template<bool radial=false,class T>
__device__ PressureTrace<T> trace(const TraceData<T>& a,PressureSite<T> site,T curvature=0) {
    if(!finite(site.normalGradient)) return {};
    auto n=site.normal;
    auto length=dot(n,n);
    if(!finite(length) || fabs(value(length)-1)>1e-8 || fabs(tangent(length))>1e-7) return {};
    for(int j=0;j<3;j++)
        if(!finite(site.point[j]) || value(site.point[j])< -1 || value(site.point[j])>2) return {};
    double h=1./a.resolution,r=a.epsilon+a.gap*h+a.shift,l=r/h;
    bool valid=true;
    T p=interpolate<T,true>(a.grid,a.resolution,a.pressure,site.point+n*r,a.support,valid);
    T q=interpolate<T,true>(a.grid,a.resolution,a.pressure,site.point+n*(r+h),a.support,valid);
    T s=interpolate<T,true>(a.grid,a.resolution,a.pressure,site.point+n*(r+2*h),a.support,valid);
    if(!valid) return {};
    T base=p;
    if constexpr(radial) {
        // Remove the common pressure gauge before multiplying.
        q=(q-p)*radialFactor(curvature,r+h);
        s=(s-p)*radialFactor(curvature,r+2*h);
        p=0;
    }
    T slope=site.normalGradient*h;
    T second=s-q*2.+p;
    T cubic=(second*(.5*(2*l+1))-(q-p-slope))/(3*l*l+6*l+2);
    T wall=p-slope*l-second*(.5*l*l)+cubic*(l*l*(2*l+3));
    if constexpr(radial) {
        // The numerator has slope G + 3H*(p_wall-base) at d=0.
        double sum=1./r+1./(r+h)+1./(r+2*h);
        wall=base+wall*sum/(sum+3.*curvature);
    }
    if(a.reference) wall=wall-*a.reference;
    return finite(wall) ? PressureTrace<T>{wall,site.normalGradient,1} : PressureTrace<T>{};
}

// Differentiate the prescribed material map twice, holding the material
// coordinates fixed. The actuator rates are constant between commands.
template<class T>
__device__ Vec<T> materialMotion(Vec<T> foot,Vec<T> n,TraceMotion motion,
                                 Vec<T>& velocity,Vec<T>& gradient,Vec<T>& strain) {
    const auto& f=*motion.frame;
    Tangent r=Tangent{foot.x,foot.y,foot.z}-f.center;
    if(motion.periodic) for(int j=0;j<3;j++) r[j]=r[j]-nearbyint(r[j].v);
    Tangent direction{n.x,n.y,n.z};
    auto v=f.velocity+spin(r,f)+stretch(r,f);
    auto dv=spin(direction,f)+stretch(direction,f);
    auto rate=stretch(direction,f)*2.;
    auto local=rotate(r,f.cosine,-f.sine);
    auto second=rotate({local.x,-local.y,0},f.cosine,f.sine)*f.rateDerivative;
    auto acc=Tangent{0,f.heaveAcceleration,0}+second+
             Tangent{r.x,r.y,0}*(f.rate*f.rate-f.spin*f.spin)+spin(stretch(r,f),f)*2.;
    if(motion.mode.count) {
        auto raw=motion.mode.evaluate(r.z.v);
        Dual shape{raw.x,r.z.d*raw.y};
        auto extra=bendRate(f,1.)*shape;
        auto secondBend=rotate({0,f.bendAcceleration*shape*f.axes.z/f.axes.x,0},f.cosine,f.sine);
        acc=acc+secondBend+(spin(extra,f)+stretch(extra,f))*2.;
        v=v+extra;
        auto dz=bendRate(f,raw.y);
        dv=dv+dz*direction.z;
        rate=rate+dz*direction.z;
        rate.z=rate.z+dot(dz,direction);
    }
    velocity=convert<T>(v);
    gradient=convert<T>(dv);
    strain=convert<T>(rate);
    return convert<T>(acc);
}

template<bool surface=false,bool radial=false,class T>
__device__ PressureTrace<T> atFoot(TraceData<T> a,const Boundary<T>& b,Vec<T> x,
                                   const Vec<T>* u,TraceMotion motion,Vec<T>* viscous=nullptr,T curvature=0) {
    if constexpr(surface) *viscous={};
    auto n=b.normal;
    auto distance=b.distance+a.shift;
    auto foot=x-n*distance;
    auto gradient=b.gradient,strain=b.strain;
    auto v=b.wall-gradient*distance;
    auto acc=motion.custom ? Vec<T>{} : materialMotion(foot,n,motion,v,gradient,strain);
    T normal=0;
    if(motion.initial) {
        if(!motion.uniform) return {};
        auto u0=motion.background;
        normal=dot(Vec<T>{u0.x,u0.y,u0.z}-v,n)/motion.dt;
    } else {
        if(motion.frame->controlJump || (motion.custom && !motion.stationary)) return {};
        // In a steady Eulerian extension n.AV = V.(A^T n).
        auto accel=motion.custom ? dot(v,b.strain-gradient) : dot(acc,n);
        normal=dot(convert<T>(motion.drive),n)-accel;
        if(motion.nu.v!=0 || motion.nu.d!=0) {
            // Relative normal velocity has no constant or linear term.
            // For a smooth no-slip wall and a locally affine extension
            // its second normal derivative is n dot Laplacian(u).
            double h=1./a.resolution,r=a.epsilon+a.gap*h+a.shift;
            bool valid=true;
            auto p=interpolate<T,true>(a.grid,a.resolution,u,foot+n*r,a.support,valid);
            auto q=interpolate<T,true>(a.grid,a.resolution,u,foot+n*(r+h),a.support,valid);
            if(!valid) return {};
            T b0=dot(p-v-gradient*r,n)/(r*r);
            T b1=dot(q-v-gradient*(r+h),n)/((r+h)*(r+h));
            if constexpr(radial) {
                b0=b0*radialFactor(curvature,r);
                b1=b1*radialFactor(curvature,r+h);
            }
            normal=normal+scalar<T>(motion.nu)*2.*(b0+(b0-b1)*(r/h));
            if constexpr(surface) {
                auto s=interpolate<T,true>(a.grid,a.resolution,u,foot+n*(r+2*h),a.support,valid);
                if(!valid) return {};
                auto l=(p-v-gradient*r)*(1./r);
                auto m=(q-v-gradient*(r+h))*(1./(r+h));
                auto z=(s-v-gradient*(r+2*h))*(1./(r+2*h));
                if constexpr(radial) {
                    l=l*radialFactor(curvature,r);
                    m=m*radialFactor(curvature,r+h);
                    z=z*radialFactor(curvature,r+2*h);
                }
                // The relative normal derivative vanishes. The body's
                // strain can still exert a normal viscous traction.
                auto slope=wallSlope(l,m,z,r/h);
                *viscous=(strain+tangentialPart(slope,n))*scalar<T>(motion.nu);
                for(int j=0;j<3;j++) if(!finite((*viscous)[j])) return {};
            }
        }
    }
    return trace<radial>(a,PressureSite<T>{foot,n,normal},curvature);
}
} // namespace arborflow::three::wall_trace
