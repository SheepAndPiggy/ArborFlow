#include "overlap.cuh"
#include "clip.cuh"
#include <OctreeNeighbors.cuh>
#include <cub/device/device_scan.cuh>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace arborflow::three::sharp {
namespace {
using Tree=octree::OcTreeDeviceView;
using Box=surface::BoxD;

__device__ Box leafBox(Tree tree,int i) {
    return octree::cellBox(tree.grid,tree.codes[i],tree.levels[i]);
}

template<class T>
__device__ bool overlap(const Box& a,const Box& b,Vec<T> shift) {
    for(int d=0;d<3;d++)
        if(a.hi[d]+value(shift[d])<=b.lo[d] || a.lo[d]+value(shift[d])>=b.hi[d])return false;
    return true;
}

// Find the first root with its upper edge strictly above the query,
// or the first root whose lower edge is at or above its upper end.
__device__ int limit(const octree::GridGeometry& g,int d,double x,double shift,bool first) {
    int lo=0,hi=g.rootCount[d];
    while(lo<hi) {
        int k=(lo+hi)/2;
        double v=octree::worldCoordinate(g,d,(k+first)*octree::unitsPerRoot(g))+shift;
        if(first ? v<=x:v<x)lo=k+1;
        else hi=k;
    }
    return lo;
}

template<class T> struct Query {
    Region<T> from,to;
    int target;
    Box box;
    Intersection<T>* pairs;
    int* event;
    Offset count=0;

    __device__ void compare(T x,T y) const {
        double scale=fabs(tangent(x))+fabs(tangent(y));
        if(value(x)==value(y) && fabs(tangent(x)-tangent(y))>8.*DBL_EPSILON*scale)
            atomicExch(event,1);
    }

    __device__ int chordSides(Vec<T> x) const {
        auto& p=to.plate;
        T a=clip::distance(p.tangent,x,p.begin),b=clip::distance(p.tangent,x,p.end);
        if constexpr(std::is_same_v<T,Dual>) {
            if(!value(a))compare(p.begin,dot(p.tangent,x));
            if(!value(b))compare(p.end,dot(p.tangent,x));
        }
        return int(value(a)<0.)+2*int(value(a)>0.)+4*int(value(b)<0.)+8*int(value(b)>0.);
    }

    // A normal slice's chord extrema occur at retained box corners or
    // at intersections of a box edge with one of the two layer limits.
    // A test of the uncut box alone would admit zero-volume donors.
    __device__ bool plateOverlap(Intersection<T>& pair) const {
        const auto& a=from.fluid.cells[pair.source];
        const auto& b=to.fluid.cells[target];
        bool old=from.plate.adjacent(a.layer),current=to.plate.adjacent(b.layer);
        if(!old && !current)return true;
        if(old && current && a.strip!=b.strip)return false;
        int strip=current?b.strip:a.strip;
        auto n=to.slab.normal;
        int sides=0;
        for(int k=0;k<8;k++) {
            auto p=clip::corner<T>(pair.box,k);
            T low=clip::distance(n,p,pair.lower),high=clip::distance(n,p,pair.upper);
            if(value(low)>=0. && value(high)<=0.)sides|=chordSides(p);
            for(int d=0;d<3;d++)if(!(k&(1<<d)) && value(n[d])!=0.) {
                auto q=clip::corner<T>(pair.box,k|(1<<d));
                T x=clip::distance(n,q,pair.lower),y=clip::distance(n,q,pair.upper);
                if(clip::opposite(low,x))sides|=chordSides(clip::crossing(p,q,low,x));
                if(clip::opposite(high,y))sides|=chordSides(clip::crossing(p,q,high,y));
            }
        }
        int required=strip==0?1:strip==1?6:8;
        if((sides&required)!=required)return false;
        if(sides&(strip==0?2:strip==1?9:4))pair.strip=strip;
        return true;
    }

    // In the translated material frame only the radial limits differ.
    // The common box may contain several disjoint angular intervals.
    __device__ void annular(const Bounds<T>& b,Vec<T> shift,int first,int end) {
        int k=to.fluid.cells[target].layer;
        if(k<0 || k>=to.rings.layers){atomicOr(event+1,8);return;}
        T lower=to.rings.radius[k],upper=to.rings.radius[k+1];
        radial::Rect<T> rect(b,to.rings);
        double near2=rect.near2(),far2=rect.far2();
        for(int j=first;j<end;j++) {
            int h=from.fluid.cells[j].layer;
            if(h<0 || h>=from.rings.layers){atomicOr(event+1,8);return;}
            T a=from.rings.radius[h],z=from.rings.radius[h+1];
            compare(a,upper);compare(z,lower);
            if(value(a)>=value(upper))break;
            if(value(z)<=value(lower))continue;
            compare(a,lower);compare(z,upper);
            T lo=radial::maximum(a,lower),hi=radial::minimum(z,upper);
            double d0=value(lo*lo),d1=value(hi*hi);
            if(fabs(d0-far2)<=radial::fuzz(d0,far2) || fabs(d1-near2)<=radial::fuzz(d1,near2))
                atomicExch(event,1);
            if(far2-d0<=radial::fuzz(d0,far2) || d1-near2<=radial::fuzz(d1,near2))continue;
            if(pairs)pairs[count]={b,lo,hi,shift,j,target};
            ++count;
        }
    }

    // A periodic normal to a plate is a signed coordinate axis. Adding
    // a displacement to both sides of a one-ulp sliver can double its
    // width or collapse it. Subtract the same material interface in
    // each frame before intersecting, using the nearer matched limit.
    __device__ void rebase(Intersection<T>& pair,const Box& source,int l,int k,int d,
                           bool lower,bool upper) const {
        if(!lower && !upper)return;
        auto n=to.slab.normal;
        double sign=value(n[d]);
        bool top=upper;
        if(lower && upper) {
            double lo=sign*(sign>0.?value(pair.box.lo[d]):value(pair.box.hi[d]));
            double hi=sign*(sign>0.?value(pair.box.hi[d]):value(pair.box.lo[d]));
            top=value(pair.upper)-lo<hi-value(pair.lower);
        }
        T old=from.slab.cut[l+top],now=to.slab.cut[k+top];
        T a=source.lo[d]-sign*old,b=source.hi[d]-sign*old;
        T x=box.lo[d]-sign*now,y=box.hi[d]-sign*now;
        pair.box.lo[d]=value(a)>value(x)?a:x;
        pair.box.hi[d]=value(b)<value(y)?b:y;
        pair.lower=pair.lower-now;
        pair.upper=pair.upper-now;
        pair.normalOrigin=now;
    }

    // Both leaf boxes are already known to overlap. Their intersection
    // is another box, cut by the tighter of each pair of slab limits.
    __device__ void visit(int leaf,const Box& source,Vec<T> shift) {
        int first=from.fluid.leafStart[leaf],end=from.fluid.leafStart[leaf+1];
        if(first==end)return;
        Bounds<T> b;
        for(int d=0;d<3;d++) {
            T lo=source.lo[d]+shift[d],hi=source.hi[d]+shift[d];
            compare(lo,T(box.lo[d]));compare(hi,T(box.hi[d]));
            b.lo[d]=value(lo)>box.lo[d] ? lo:T(box.lo[d]);
            b.hi[d]=value(hi)<box.hi[d] ? hi:T(box.hi[d]);
        }
        if(to.fluid.axis>=0) {
            annular(b,shift,first,end);
            return;
        }
        auto n=to.slab.normal;
        Vec<T> x,y;
        clip::extremes(b,n,x,y);
        int k=to.fluid.cells[target].layer;
        T lower=to.slab.cut[k],upper=to.slab.cut[k+1];
        T delta=dot(n,shift);
        int axis=-1;
        if(to.fluid.plate>=0 && value(delta)!=0.)
            for(int d=0;d<3;d++)if(to.tree.grid.isPeriodic(d) && value(n[d])!=0.)axis=d;
        if(axis<0 && (value(clip::distance(n,x,upper))>=0. || value(clip::distance(n,y,lower))<=0.))return;
        for(int j=first;j<end;j++) {
            int l=from.fluid.cells[j].layer;
            T a=from.slab.cut[l]+delta,z=from.slab.cut[l+1]+delta;
            // Identical material interfaces can differ by an addition
            // roundoff when each pose is built independently.
            double eps=4.*DBL_EPSILON*(fabs(value(delta))+fabs(value(a))+fabs(value(z))+
                                     fabs(value(lower))+fabs(value(upper)));
            compare(a,upper);compare(z,lower);
            if(value(a)>=value(upper)-eps)break;
            if(value(z)<=value(lower)+eps)continue;
            compare(a,lower);compare(z,upper);
            T lo=value(a)>value(lower)+eps?a:lower;
            T hi=value(z)<value(upper)-eps?z:upper;
            Intersection<T> pair{b,lo,hi,shift,j,target};
            if(axis>=0) {
                rebase(pair,source,l,k,axis,fabs(value(a-lower))<=eps,fabs(value(z-upper))<=eps);
                if(value(pair.box.lo[axis])>=value(pair.box.hi[axis]))continue;
                clip::extremes(pair.box,n,x,y);
            }
            if(value(clip::distance(n,x,pair.upper))>=0. || value(clip::distance(n,y,pair.lower))<=0.)continue;
            if constexpr(std::is_same_v<T,Dual>)for(int v=0;v<8;v++) {
                auto vertex=clip::corner<T>(pair.box,v);
                T p=dot(vertex,n);
                compare(p,pair.lower);compare(p,pair.upper);
            }
            if(to.fluid.plate>=0 && !plateOverlap(pair))continue;
            if(pairs)pairs[count]=pair;
            ++count;
        }
    }

    // Traverse only overlapping Morton subtrees. The end of a subtree
    // determines the next sibling or ancestor, so no per-thread stack.
    __device__ void traverse(Vec<T> shift) {
        auto& tree=from.tree;
        auto& grid=tree.grid;
        int lo[3],hi[3];
        for(int d=0;d<3;d++) {
            lo[d]=limit(grid,d,box.lo[d],value(shift[d]),true);
            hi[d]=limit(grid,d,box.hi[d],value(shift[d]),false);
            if(lo[d]>=hi[d])return;
        }
        unsigned units=octree::unitsPerRoot(grid);
        for(int z=lo[2];z<hi[2];z++)for(int y=lo[1];y<hi[1];y++)for(int x=lo[0];x<hi[0];x++) {
            auto code=morton::encode(x*units,y*units,z*units);
            auto end=octree::lastDescendant(grid,code,octree::kBaseLevel)+1;
            auto level=octree::kBaseLevel;
            while(code<end) {
                auto b=octree::cellBox(grid,code,level);
                if(overlap(b,box,shift)) {
                    auto leaf=octree::findLeaf(tree.codes,tree.count,code);
                    if(tree.levels[leaf]>level) {++level;continue;}
                    visit(leaf,b,shift);
                }
                code=octree::lastDescendant(grid,code,level)+1;
                while(level>octree::kBaseLevel &&
                      !(code & octree::lastDescendant(grid,0,level-1)))--level;
            }
        }
    }
};

template<class T>
__device__ bool aligned(const Rings<T>& a,const Rings<T>& b,Vec<T> shift) {
    for(int d=0;d<3;d++)if(d!=a.axis) {
        T x=a.centreAtCut()[d]+shift[d],y=b.centreAtCut()[d];
        double eps=32.*DBL_EPSILON;
        if(!(fabs(value(x-y))<=eps*(1.+fabs(value(x))+fabs(value(y))) &&
             fabs(tangent(x-y))<=eps*(1.+fabs(tangent(x))+fabs(tangent(y)))))return false;
    }
    for(int k=0;k<2;k++) {
        T x=a.radius[k*a.layers],y=b.radius[k*b.layers];
        if(value(x)!=value(y) || tangent(x)!=tangent(y))return false;
    }
    return true;
}

template<class T>
__device__ bool sameCoordinate(T x,T y) {
    constexpr double eps=32.*DBL_EPSILON;
    return fabs(value(x-y))<=eps*(1.+fabs(value(x))+fabs(value(y))) &&
           fabs(tangent(x-y))<=eps*(1.+fabs(tangent(x))+fabs(tangent(y)));
}

template<class T>
__device__ bool alignedPlate(const Region<T>& a,const Region<T>& b,Vec<T> shift) {
    auto& p=a.plate;
    auto& q=b.plate;
    for(int d=0;d<3;d++)if(!sameCoordinate(p.tangent[d],q.tangent[d]))return false;
    T delta=dot(p.tangent,shift);
    return sameCoordinate(a.slab.cut[p.plane]+dot(a.slab.normal,shift),b.slab.cut[q.plane]) &&
           sameCoordinate(p.begin+delta,q.begin) && sameCoordinate(p.end+delta,q.end);
}

template<class T,bool fill>
__global__ void search(Region<T> from,Region<T> to,Vec<T> shift,const Vec<T>* update,mesh3d::LeafMapView3D map,
                       Offset* counts,const Offset* start,Intersection<T>* pairs,int* status) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=to.fluid.count)return;
    if(update) {
        shift=*update;
        for(int d=0;d<3;d++) {
            auto& g=from.tree.grid;
            double v=value(shift[d]),t=tangent(shift[d]);
            if(!isfinite(v) || !isfinite(t)) {atomicOr(status+1,2);counts[i]=0;return;}
            if(t!=0. && (v==0. || (g.isPeriodic(d) && fmod(v,g.upper[d]-g.origin[d])==0.)))
                atomicExch(status,1);
        }
    }
    if(!i && !fill && to.fluid.axis>=0 && !aligned(from.rings,to.rings,shift))atomicOr(status+1,4);
    if(!i && !fill && to.fluid.plate>=0 && !alignedPlate(from,to,shift))atomicOr(status+1,16);
    auto leaf=to.fluid.cells[i].leaf;
    Query<T> q{from,to,i,leafBox(to.tree,leaf),fill?pairs+start[i]:nullptr,status};
    if(map.newCount) {
        auto a=map.oldForNew(leaf);
        for(unsigned k=a.begin;k<a.end;k++)q.visit(k,leafBox(from.tree,k),shift);
    } else {
        unsigned mask=0;
        Vec<T> image{};
        auto& grid=from.tree.grid;
        for(int d=0;d<3;d++)if(grid.isPeriodic(d)) {
            double length=grid.upper[d]-grid.origin[d];
            shift[d]=shift[d]-length*trunc(value(shift[d])/length);
            if(value(shift[d])!=0.) {
                mask|=1u<<d;
                image[d]=value(shift[d])<0.?length:-length;
            }
        }
        for(unsigned m=mask;;m=(m-1)&mask) {
            auto s=shift;
            for(int d=0;d<3;d++)if(m&(1u<<d))s[d]=s[d]+image[d];
            q.traverse(s);
            if(!m)break;
        }
    }
    if constexpr(fill) {
        if(q.count!=start[i+1]-start[i])atomicOr(status+1,1);
    } else counts[i]=q.count;
}

template<class T,bool fill>
__global__ void sections(int n,const Intersection<T>* pairs,Rings<T> rings,Offset* counts,
                         const Offset* start,radial::Tile<T>* tiles,int* status) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    auto& a=pairs[i];
    radial::Writer<T> w{fill?tiles+start[i]:nullptr,i,fill?int(start[i+1]-start[i]):0,status};
    radial::Rect<T> rect(a.box,rings);
    w.angular(rect,a.lower,a.upper,a.box.lo[rings.axis],a.box.hi[rings.axis],false);
    if(!w.count || (fill && w.capacity!=w.count))atomicOr(status,8);
    if constexpr(!fill)counts[i]=w.count;
}

int prefix(int n,Offset* counts,Offset* start,gpu::DeviceArray<std::byte>& temp) {
    std::size_t size=0;
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,size,counts,start,n+1),"size overlap scan");
    temp.resizeDiscard(size);
    gpu::check(cub::DeviceScan::ExclusiveSum(temp.data(),size,counts,start,n+1),"overlap scan");
    Offset length;
    gpu::check(cudaMemcpy(&length,start+n,sizeof(Offset),cudaMemcpyDeviceToHost),"overlap size");
    if(!length || length>=INT_MAX)throw std::runtime_error("empty or excessive overlap table");
    return int(length);
}
}

template<class T>
Overlay<T> Overlaps<T>::build(Region<T> a,Region<T> b,Vec<T> shift) {
    return make(a,b,shift,nullptr);
}
template<class T>
Overlay<T> Overlaps<T>::buildDevice(Region<T> a,Region<T> b,const Vec<T>* shift) {
    if(!shift)throw std::invalid_argument("missing device translation");
    return make(a,b,{},shift);
}
template<class T>
Overlay<T> Overlaps<T>::make(Region<T> a,Region<T> b,Vec<T> shift,const Vec<T>* update) {
    if(a.fluid.axis!=b.fluid.axis || !a.tree.count || !b.tree.count ||
       !a.fluid.leafStart || !b.fluid.leafStart || !a.fluid.count || !b.fluid.count)
        throw std::invalid_argument("incompatible overlap regions");
    bool rings=a.fluid.axis>=0;
    if((a.fluid.plate>=0)!=(b.fluid.plate>=0))throw std::invalid_argument("incompatible plate regions");
    for(const auto& region:{a,b}) {
        if(region.fluid.plate>=0 && (region.plate.plane!=region.fluid.plate ||
           region.plate.plane<1 || region.plate.plane>=region.slab.layers || rings))
            throw std::invalid_argument("missing finite plate footprint");
        if(!rings && !region.slab.cut)throw std::invalid_argument("missing slab limits");
        if(rings && (region.fluid.open || region.rings.axis!=region.fluid.axis ||
                     region.fluid.deviceCentre!=region.rings.deviceCentre ||
                     !region.rings.radius || region.rings.layers<2 || region.rings.outlet!=-1))
            throw std::invalid_argument("overlap requires two closed annuli");
        if(rings && !region.rings.deviceCentre)for(int d=0;d<3;d++) {
            Dual x=region.fluid.centre[d],y=region.rings.centre[d];
            if(x.v!=y.v || x.d!=y.d)throw std::invalid_argument("inconsistent annular centre");
        }
    }
    bool stationary=true,event=a.fluid.contact || b.fluid.contact;
    for(int d=0;d<3;d++) {
        Dual x=a.slab.normal[d],y=b.slab.normal[d],t=shift[d];
        if(!rings && (x.v!=y.v || x.d!=y.d))throw std::invalid_argument("overlap requires parallel planes");
        if(!std::isfinite(t.v) || !std::isfinite(t.d))throw std::invalid_argument("nonfinite displacement");
        auto& g=a.tree.grid;
        auto& h=b.tree.grid;
        if(g.isPeriodic(d)!=h.isPeriodic(d) || (g.isPeriodic(d) &&
            (g.origin[d]!=h.origin[d] || g.upper[d]!=h.upper[d])))
            throw std::invalid_argument("incompatible periodic windows");
        stationary=stationary && t.v==0.;
        if(t.d!=0. && (t.v==0. || (g.isPeriodic(d) && std::fmod(t.v,g.upper[d]-g.origin[d])==0.)))
            event=true;
    }
    mesh3d::LeafMapView3D map{};
    if(!update && stationary && a.tree.grid==b.tree.grid)
        map=a.tree.codes==b.tree.codes ? mesh3d::LeafMapView3D::identity(a.tree.count):
                                        leafMap_.build(a.tree,b.tree);
    int n=b.fluid.count;
    counts_.resizeDiscard(n+1);counts_.fillBytes(0);
    start_.resizeDiscard(n+1);status_.resizeDiscard(2);status_.fillBytes(0);
    search<T,false><<<blocks(n),threads>>>(a,b,shift,update,map,counts_.data(),nullptr,nullptr,status_.data());
    int length=prefix(n,counts_.data(),start_.data(),temp_);
    pairs_.resizeDiscard(length);
    search<T,true><<<blocks(n),threads>>>(a,b,shift,update,map,counts_.data(),start_.data(),pairs_.data(),status_.data());
    gpu::check(cudaGetLastError(),"index common refinement");
    auto status=status_.download();
    if(status[1]&4)throw std::invalid_argument("material translation must map both cylindrical walls");
    if(status[1]&16)throw std::invalid_argument("material translation must map the plate and both tips");
    if(status[1])throw std::runtime_error("invalid overlap count or displacement");
    Overlay<T> result{a,b,pairs_.data(),start_.data(),length,bool(status[0]||event)};
    if(rings) {
        status_.fillBytes(0);
        counts_.resizeDiscard(length+1);counts_.fillBytes(0);
        tileStart_.resizeDiscard(length+1);
        sections<T,false><<<blocks(length),threads>>>(length,pairs_.data(),b.rings,counts_.data(),
                                                       nullptr,nullptr,status_.data());
        int count=prefix(length,counts_.data(),tileStart_.data(),temp_);
        tiles_.resizeDiscard(count);
        sections<T,true><<<blocks(length),threads>>>(length,pairs_.data(),b.rings,nullptr,
                                                     tileStart_.data(),tiles_.data(),status_.data());
        gpu::check(cudaGetLastError(),"tile annular intersections");
        status=status_.download();
        if(status[0])throw std::runtime_error("invalid annular intersection tiling");
        result.contact|=bool(status[1]);
        result.tileStart=tileStart_.data();result.tiles=tiles_.data();
    }
    return result;
}

template class Overlaps<double>;
template class Overlaps<Dual>;
} // namespace arborflow::three::sharp
