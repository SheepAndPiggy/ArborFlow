#pragma once
#include <arborflow/three/types.cuh>

namespace arborflow::three {
__device__ inline Tangent rotate(Tangent u,Dual c,Dual s) {
    return {c*u.x-s*u.y,s*u.x+c*u.y,u.z};
}
__device__ inline Tangent stretch(Tangent u,const Frame& frame) {
    auto p=rotate(u,frame.cosine,-frame.sine);
    return rotate({p.x,-p.y,0},frame.cosine,frame.sine)*frame.rate;
}
__device__ inline Tangent spin(Tangent u,const Frame& frame) {
    return {-frame.spin*u.y,frame.spin*u.x,0};
}
} // namespace arborflow::three
