#pragma once
#include <arborflow/three/solver.cuh>
#include <numbers>

namespace benchmark_case {
using namespace arborflow::three;
constexpr double wave=2*std::numbers::pi;

template<class T,bool tgv>
__global__ void periodicField(Grid g,Vec<T>* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=27*g.count) return;
    auto p=g.cells[k/27].node(k%27)*wave;
    if constexpr(tgv) {
        u[k]={sin(p.x)*cos(p.y)*cos(p.z),-cos(p.x)*sin(p.y)*cos(p.z),0.};
    } else {
        u[k]={.5*(sin(p.z)+cos(p.y)),.5*(sin(p.x)+cos(p.z)),.5*(sin(p.y)+cos(p.x))};
    }
}
template<class T,bool tgv>
void periodic(Grid g,const Options&,Vec<T>* u) {
    periodicField<T,tgv><<<(27*g.count+127)/128,128>>>(g,u);
}
} // namespace benchmark_case
