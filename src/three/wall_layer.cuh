#pragma once
#include <arborflow/three/types.cuh>
#include <math_constants.h>
#include <type_traits>

namespace arborflow::three::wall_layer {
// One complete warp per wall station. Lengths are measured into the
// fluid. U1 and U2 are tangential velocities at 0.6*h and h. G is the
// tangential pressure gradient minus the imposed body acceleration.
template<class T> struct Input { T nu,h,k,G,U1,U2; };
template<class T> struct Result {
    T shear,acceleration,middle; // predicted middle velocity at 0.8*h
    std::int64_t roots; // number of detected brackets, -1 on invalid data
    double residual;
};
namespace detail {
constexpr double inner=.6,middle=.8;
// Positive half of the 32-point Gauss-Legendre rule. The lanes
// read adjacent pairs from the same read-only device table.
static __device__ const double2 gl[]={
    {0.048307665687738317,0.096540088514727798},
    {0.14447196158279649,0.095638720079274861},
    {0.23928736225213706,0.093844399080804566},
    {0.33186860228212767,0.091173878695763891},
    {0.42135127613063533,0.087652093004403811},
    {0.50689990893222936,0.083311924226946749},
    {0.5877157572407623,0.078193895787070311},
    {0.66304426693021523,0.072345794108848505},
    {0.73218211874028971,0.065822222776361849},
    {0.79448379596794239,0.058684093478535544},
    {0.84936761373256997,0.050998059262376175},
    {0.89632115576605209,0.042835898022226683},
    {0.93490607593773967,0.034273862913021431},
    {0.96476225558750639,0.025392065309262059},
    {0.98561151154526838,0.01627439473090567},
    {0.99726386184948157,0.0070186100094700964},
};
__device__ inline double2 quadrature() {
    int lane=threadIdx.x%32;
    auto q=gl[lane/2];
    // Map the Legendre coordinate to t^2 with t in [0,1].
    double t=.5*(1.+(lane&1?q.x:-q.x));
    return {t*t,q.y*t};
}
__device__ inline double sum(double r) {
    for(int i=16;i;i/=2) r+=__shfl_xor_sync(0xffffffffu,r,i);
    return r;
}
__device__ inline Dual sum(Dual r) { return {sum(r.v),sum(r.d)}; }
__device__ inline double cubeRoot(double a) { return cbrt(a); }
__device__ inline Dual cubeRoot(Dual a) {
    double r=cbrt(a.v);
    return {r,a.d/(3.*r*r)};
}
__device__ inline double damping(double z) { return -expm1(-z/17.); }
__device__ inline Dual damping(Dual z) {
    double d=damping(z.v);
    return {d,(1.-d)*z.d/17.};
}
// All calculations use h and nu/h as length and speed units. w is
// the triple of quadrature weights for wall shear, pressure, advection.
template<class T> struct Node {
    T s;
    Vec<T> w;
    __device__ Vec<T> row(T scale) const {
        T z=s*scale,d=damping(z);
        return w*(1./(1.+.41*z*d*d));
    }
};
template<class T> struct State {
    T unit,h,K,P,F,d,v0,v1;
    Node<T> front,mid,back;
    __device__ State(Input<T> p) {
        unit=p.nu/p.h; h=p.h;
        K=p.k*p.h;
        F=p.G*p.h/(unit*unit);
        // Smooth the pressure and shear scales only at y+ ~ 1e-3.
        P=cubeRoot(F*F+1.e-18);
        d=value(P)<=16. ? T(1.) : 4./root(P);
        v0=p.U1/(unit*(1.-K*inner));
        v1=p.U2/(unit*(1.-K))-v0;
        T u=value(d)<inner ? d : T(inner);
        T v=value(d)<inner ? T(inner) : d;
        front=node(0.,u);
        mid=node(u,v);
        back=node(v,1.);
    }
    __device__ T Y(T s) const { T k=K*s; return s*(1.-k+k*k/3.); }
    __device__ Node<T> node(T a,T b) const {
        auto q=quadrature();
        T s=a+(b-a)*q.x,m=1.-K*s;
        T r=value(s)<value(d) ? s : d,k=K*r;
        T w=q.y*(b-a)/(m*m*m);
        // Use the part of the pressure source left after complete
        // outer cancellation. This avoids subtracting two large
        // nearly equal integrated terms around reattachment.
        T J=Y(r)-r*r/d*(.5-2.*k/3.+.25*k*k);
        return {s,{w,w*J,w*(Y(s)-J)}};
    }
    __device__ Vec<T> reduce(Vec<T> p) const { return {sum(p.x),sum(p.y),sum(p.z)}; }
    struct Coeff { T tau,C; };
    __device__ Coeff solve(T theta) const {
        T z=root(theta+P);
        auto a=front.row(z),b=back.row(z);
        if(value(d)<inner) a=a+mid.row(z);
        else b=b+mid.row(z);
        a=reduce(a); b=reduce(b);
        T den=a.x*b.z-a.z*b.x;
        if(!(value(den)>0.))return {T(CUDART_NAN),T(CUDART_NAN)};
        T u=v0-a.y*F,v=v1-b.y*F;
        return {(b.z*u-a.z*v)/den,(a.x*v-b.x*u)/den};
    }
    __device__ T residual(T theta) const {
        T tau=solve(theta).tau;
        return theta-root(tau*tau+1.e-12);
    }
    __device__ Result<T> result(T theta,double residual) const {
        auto f=solve(theta);
        T z=root(theta+P);
        T split=value(d)<=inner ? T(inner) : value(d)>=middle ? T(middle) : d;
        auto v=reduce(node(inner,split).row(z)+node(split,middle).row(z));
        T m=(v0+v.x*f.tau+v.y*F+v.z*f.C)*(1.-K*middle)*unit;
        return {f.tau*unit*unit,(f.C-F)*unit*unit/h,m,1,residual};
    }
};
struct Root { double theta,error; int count; };
// Scan for additional sign changes before refining. Roots at a
// sample are counted only once. This does not certify uniqueness.
__device__ inline Root locate(const State<double>& state) {
    double lo=0.,hi=0.,last=0.,f=state.residual(0.);
    if(!isfinite(f))return {0.,0.,-1};
    int count=0;
    for(int i=-80;i<=80;i++) {
        double x=exp2(.25*i),r=state.residual(x);
        if(!isfinite(r))return {0.,0.,-1};
        if((f<0.)!=(r<0.)) { lo=last;hi=x;count++; }
        last=x;f=r;
    }
    if(count!=1)return {0.,0.,count};
    for(int i=0;i<48;i++) {
        double x=(lo+hi)*.5,r=state.residual(x);
        if(!isfinite(r))break;
        // Scale by the full squared damping speed, which also
        // remains finite when the wall stress vanishes.
        double error=fabs(r)/(1.+x+state.P);
        if(error<2.e-14)return {x,error,1};
        if(r<0.)lo=x;else hi=x;
    }
    return {0.,0.,-1};
}
} // namespace detail
template<class T>
__device__ inline Result<T> estimate(Input<T> p) {
    Input<double> primal{value(p.nu),value(p.h),value(p.k),value(p.G),value(p.U1),value(p.U2)};
    if(!(primal.nu>0. && primal.h>0. && primal.k*primal.h<1. &&
         isfinite(primal.nu+primal.h+primal.k+primal.G+primal.U1+primal.U2)))
        return {{},{},{},-1,0.};
    detail::State<double> state(primal);
    auto r=detail::locate(state);
    if(r.count!=1)return {{},{},{},r.count,r.error};
    Result<T> result;
    if constexpr(std::is_same_v<T,double>) {
        result=state.result(r.theta,r.error);
    } else {
        // Implicit derivative of the accepted branch, excluding the
        // discrete bracket choices and bisection iterations.
        detail::State<Dual> fixed({primal.nu,primal.h,primal.k,primal.G,primal.U1,primal.U2});
        double slope=fixed.residual({r.theta,1.}).d;
        detail::State<Dual> s(p);
        if(!(fabs(slope)>=1.e-8))return {{},{},{},-1,0.};
        double derivative=-s.residual(r.theta).d/slope;
        if(!isfinite(derivative))return {{},{},{},-1,0.};
        result=s.result({r.theta,derivative},r.error);
    }
    if(!isfinite(value(result.shear)+value(result.acceleration)+value(result.middle)) ||
       !isfinite(tangent(result.shear)+tangent(result.acceleration)+tangent(result.middle)))
        return {{},{},{},-1,0.};
    return result;
}
} // namespace arborflow::three::wall_layer
