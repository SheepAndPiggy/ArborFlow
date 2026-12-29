#pragma once
#include "slab.cuh"

namespace arborflow::three::sharp {

struct Gauss8 {
    double point,w;
    __device__ explicit Gauss8(int i) {
        constexpr double x[]={.019855071751231884,.10166676129318663,.23723379504183551,.4082826787521751,
                              .5917173212478249,.7627662049581645,.8983332387068134,.9801449282487681};
        constexpr double weight[]={.05061426814518813,.11119051722668724,.15685332293894364,.18134189168918099,
                                   .18134189168918099,.15685332293894364,.11119051722668724,.05061426814518813};
        point=x[i];w=weight[i];
    }
};

// Tensor-product Gauss-Legendre after the Duffy triangle map. Eight
// points per axis integrate polynomials of total degree <=14 including
// the linear Jacobian factor. Unit triangle weights sum to 1/2.
struct TriangleRule {
    static constexpr int count=64;
    double r,s,w;
    __device__ explicit TriangleRule(int id) {
        Gauss8 x(id&7),y(id>>3);
        r=x.point;s=(1.-r)*y.point;w=(1.-r)*x.w*y.w;
    }
    template<class T>
    __device__ Vec<T> point(Vec<T> a,Vec<T> b,Vec<T> c) const {
        return a+(b-a)*r+(c-a)*s;
    }
};
} // namespace arborflow::three::sharp
