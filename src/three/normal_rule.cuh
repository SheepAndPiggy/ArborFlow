#pragma once
#include <arborflow/three/types.cuh>

namespace arborflow::three::normal_rule {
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
__device__ inline double damping(double z) { return -expm1(-z/17.); }
__device__ inline Dual damping(Dual z) {
    double d=damping(z.v);
    return {d,(1.-d)*z.d/17.};
}
} // namespace arborflow::three::normal_rule
