#include "forest.cuh"
#include <arborflow/three/boundary.cuh>
#include <OctreeNeighbors.cuh>

namespace arborflow::three {
namespace {
// The reference derivatives are h times the physical gradient. The
// resulting sensor has velocity units and is invariant under translation.
template<class T>
__global__ void indicator(Grid g,const Vec<T>* u,const Boundary<T>* wall,double tolerance,
                          int limit,std::uint8_t* level) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    double peak=0;
    for(int j=0;j<nodes;j++) {
        int k=c*nodes+j;
        if(wall && value(wall[k].mu0)<1) continue;
        Point curl{};
        for(int a=0;a<3;a++) {
            int m=coordinate(j,a),b=(a+1)%3,d=(a+2)%3;
            for(int l=0;l<3;l++) {
                auto v=value(u[k+(l-m)*stride(a)]);
                curl[d]+=deriv(m,l)*v[b];
                curl[b]-=deriv(m,l)*v[d];
            }
        }
        peak=fmax(peak,dot(curl,curl));
    }
    // Change at most one level per visit. A factor-four hysteresis
    // exceeds the factor two caused solely by halving h.
    int l=g.levels[c];
    if(peak>tolerance*tolerance) l=min(l+1,limit);
    else if(peak<tolerance*tolerance/16) l=max(l-1,1);
    level[c]=l>1 ? l : 0;
}

// Every requested region is an old Morton interval. If its lower
// endpoint is already inside a finer leaf, the entire region has
// split by at least one level and this request is satisfied.
__global__ void mark(Grid old,const std::uint8_t* target,octree::OcTreeDeviceView tree,
                     const RootShift* window,unsigned* marks) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=old.count || target[c]<=1) return;
    auto key=old.codes[c];
    if(window) key=window->map(key,tree.grid,-1);
    auto id=octree::findLeaf(tree.codes,tree.count,key);
    if(tree.levels[id]<target[c]) atomicOr(marks+id/4,1u<<(8*(id%4)));
}
}
#if __has_include(<Refinement3D.hpp>)
template<class T>
void Forest::queueWake(Grid old,const Vec<T>* u,const Boundary<T>* band,double tolerance) {
    auto tree=tree_.deviceView();
    if(window_.shift() || int(tree.count)!=old.count)
        throw std::logic_error("wake targets require the unshifted previous layout");
    targets_.resizeDiscard(old.count);
    indicator<<<blocks(old.count),threads>>>(old,u,band,tolerance,options_.level,targets_.data());
    gpu::check(cudaGetLastError(),"DG wake requests");
    // Snapshot old Morton intervals before updating the moving BVH.
    requests_.setLeafTargets(tree,{targets_.data(),targets_.size()});
    wakeQueued_=true;
}
template void Forest::queueWake(Grid,const Point*,const Boundary<double>*,double);
template void Forest::queueWake(Grid,const Tangent*,const Boundary<Dual>*,double);
#endif

template<class T>
bool Forest::refineWake(Grid old,const Vec<T>* u,const Boundary<T>* band,double tolerance) {
    targets_.resizeDiscard(old.count);
    indicator<<<blocks(old.count),threads>>>(old,u,band,tolerance,options_.level,targets_.data());
    gpu::check(cudaGetLastError(),"DG vorticity indicator");
    bool changed=false;
    for(int level=1;level<options_.level;level++) {
        auto tree=tree_.deviceView();
        marks_.resizeDiscard((tree.count+3)/4);
        marks_.fillBytes(0);
        mark<<<blocks(old.count),threads>>>(old,targets_.data(),tree,window_.shift(),marks_.data());
        gpu::check(cudaGetLastError(),"mark wake refinements");
        if(!tree_.splitLeaves(reinterpret_cast<const std::uint8_t*>(marks_.data()))) break;
        changed=true;
    }
    if(changed) {
        window_.invalidate();
        tree_.balance();
        balanceSeams();
    }
    return changed;
}
template bool Forest::refineWake(Grid,const Point*,const Boundary<double>*,double);
template bool Forest::refineWake(Grid,const Tangent*,const Boundary<Dual>*,double);
} // namespace arborflow::three
