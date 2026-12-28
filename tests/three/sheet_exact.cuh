#pragma once
#include "three/basis.cuh"
namespace sheet_case {
using namespace arborflow::three;
constexpr double wave=2*pi, amplitude=.125, nu=.01;
constexpr int samples=256;

// A sheet spans the x,z directions. The fluid is a periodic column
// s=(y-Y(t)) mod 1. Its two endpoints have independent tangential stress.
template<class T> struct Polynomial {
    T f,d,dd,ddd;
};
template<class T>
__device__ Polynomial<T> polynomial(T s) {
    // s^2(1-s)^3 and its first three derivatives
    return {s*s*(1-s)*(1-s)*(1-s), s*(2+s*(-9+s*(12-5*s))),
            2+s*(-18+s*(36-20*s)), -18+s*(72-60*s)};
}

template<class T> struct State {
    Vec<T> velocity,source;
    T pressure;
};
template<class T>
__device__ State<T> exact(double x,T s,double t,T speed,T acceleration) {
    // H(s)=F(1-s). Use a streamfunction to make the exact field solenoidal.
    auto f=polynomial(s),h=polynomial<T>(1-s);
    double a=sin(wave*(x-t)), b=cos(wave*(x-t));
    T psi=f.f*a+h.f*b, u=f.d*a-h.d*b, v=-wave*(f.f*b-h.f*a);
    T ut=f.d*b+h.d*a,uy=f.dd*a+h.dd*b;
    // u_t+u.grad(u)+grad(p)-nu*laplace(u) on the smooth open interval.
    // Motion terms cancel between d_t, transport and p_y. No delta force.
    T gx=wave*(u-1)*ut+v*uy-wave*amplitude*(1-2*s)*a
         -nu*(f.ddd*a-h.ddd*b-wave*wave*u);
    T gy=wave*wave*(u-1)*psi-wave*v*ut-2*amplitude*b
         +nu*(wave*(f.dd*b-h.dd*a)+wave*wave*v);
    return {{u,v+speed,0},{gx,gy,0},amplitude*(1-2*s)*b-acceleration*(s-.5)};
}
} // namespace sheet_case
