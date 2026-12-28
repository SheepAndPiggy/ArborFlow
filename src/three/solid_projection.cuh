#pragma once
#include "surface_projection.cuh"

namespace arborflow::three::surface_detail {
__device__ inline Dual ramp(Dual x) {
    if(x.v<=0.)return 0.;
    if(x.v>=1.)return 1.;
    return x*x*x*(10.+x*(6.*x-15.));
}

// Shape regularization of the *background* projection. Compatible
// faces can define one ray. For opposite surfaces a tie has no such
// ray, and the directional part of the kernel must vanish.
struct SolidProjection {
    Tangent normal;
    Dual depth,confidence;
};
__device__ inline SolidProjection solidProjection(surface::LbvhView view,
        const mesh::Triangle* topology,const unsigned* ids,const Tangent* vertices,
        const double* point,const int* parents,Dual distance,Tangent nearest,double radius) {
    bool inside=distance.v<0.;
    constexpr double cutoff=1.04; // beyond this radius the relative weight is below 4e-18
    double radius2=radius*radius*cutoff*cutoff;
    int first=view.triangleCount-1;
    Tangent sum{},guide{};
    Dual active=0.,total=0.,depth=0.,confidence=1.;
    Dual noCorner=1.,noAlignedFace=1.;
    for(int i=0;;) {
        if(surface::boxDistanceSq(view.boxes[i],point)<=radius2) {
            if(i<first) { i=view.left[i]; continue; }
            int t=i-first;
            double q[3];
            int f=surface::closestPointOnTriangle(view.triangles[t],point,q);
            Point v{q[0]-point[0],q[1]-point[1],q[2]-point[2]};
            double r2=dot(v,v);
            if(r2<=radius2) {
                surface::NearestResult candidate{sqrt(r2),{},inside ? -1 : 1,t};
                Tangent ray;
                Dual d=distanceNormal(view,topology,ids,vertices,point,candidate,ray,nullptr,f);
                if(d.v*distance.v>0.) {
                    auto w=distance/d;
                    for(int j=0;j<10;j++) w=w*w;
                    auto agreement=ramp((dot(ray,nearest)-.5)/.25);
                    if(inside) {
                        // The product includes every competing sheet. Selecting
                        // only the runner-up introduces another switching surface.
                        total=total+w;
                        depth=depth+d*w;
                        auto gap=ramp((d-distance)/(distance*.03125));
                        confidence=confidence*(agreement+(1.-agreement)*gap);
                    } else {
                        // At a symmetric bend both feet may be equally close.
                        // Use a narrower average for the radial fallback, so
                        // it remains continuous when their order changes.
                        auto close=w;
                        for(int j=0;j<6;j++) close=close*close;
                        guide=guide+ray*(close*agreement);
                    }
                    // Retain the same plane contribution when a closest
                    // feature crosses an edge. Compare with its own radial
                    // direction on the fluid side to avoid a tie-break bias.
                    auto m=ray;
                    if(f!=surface::FeatureFace) {
                        auto face=topology[ids[t]];
                        auto a=vertices[face.v1]-vertices[face.v0];
                        auto b=vertices[face.v2]-vertices[face.v0];
                        m=cross(a,b);
                        m=m*(1/root(dot(m,m)));
                    }
                    auto align=inside ? dot(m,nearest) : dot(m,ray);
                    auto factor=inside ? ramp((align-.5)/.2) : agreement*ramp((align-.99)/.008);
                    if(!inside) {
                        // Near a sharp exterior rim keep the radial normal
                        // unless a face is nearly aligned with that ray.
                        noCorner=noCorner*(1.-w*ramp((.99-align)/.04));
                        noAlignedFace=noAlignedFace*(1.-w*agreement*ramp((align-.9998)/.00015));
                    }
                    active=active+w*factor;
                    sum=sum+m*(w*factor);
                }
            }
        }
        while(i && i==view.right[parents[i]]) i=parents[i];
        if(!i) break;
        i=view.right[parents[i]];
    }
    Dual effective=distance;
    if(inside && total.v>0.)effective=distance+(depth/total-distance)*(1.-confidence);
    if(!inside && dot(guide,guide).v>0.)nearest=guide*(1/root(dot(guide,guide)));
    if(active.v<=0.)return {nearest,effective,confidence};
    auto blend=ramp(active)*(1.-noAlignedFace*(1.-noCorner));
    auto direction=sum*(blend/active)+nearest*(1.-blend);
    return {direction*(1/root(dot(direction,direction))),effective,confidence};
}
} // namespace arborflow::three::surface_detail
