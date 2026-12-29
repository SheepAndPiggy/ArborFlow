#pragma once
#include "clip.cuh"
#include "overlap.cuh"

namespace arborflow::three::sharp::common {

// A point strictly between the two projected extremes of a fragment.
template<class T>
__device__ Vec<T> anchor(const Intersection<T>& pair,Vec<T> n) {
    Vec<T> a,b;
    clip::extremes(pair.box,n,a,b);
    T lo=dot(n,a),hi=dot(n,b);
    T l=value(pair.lower)>value(lo)?pair.lower:lo;
    T u=value(pair.upper)<value(hi)?pair.upper:hi;
    return a+(b-a)*((l-lo+ (u-lo))*(.5/(hi-lo)));
}

// The six Cartesian sides are outward oriented. Plane sections are
// ordered along +n, so the lower cap needs its orientation reversed.
template<class T>
__device__ void polygon(const Intersection<T>& pair,Vec<T> n,int side,Polygon<T>& p,int* error) {
    auto b=pair.box;
    if(side<6) {
        int axis=side/2;
        if(side&1)b.lo[axis]=b.hi[axis];
        else b.hi[axis]=b.lo[axis];
        clip::rectangle(p,b,axis,side&1?1:-1);
        Polygon<T> tmp;
        clip::half(p,tmp,n,pair.lower,1,error);
        clip::half(tmp,p,n,pair.upper,-1,error);
    } else {
        Vec<T> x,y;
        clip::extremes(b,n,x,y);
        T cut=side==6?pair.lower:pair.upper;
        p.count=0;
        if(value(clip::distance(n,x,cut))>=0. || value(clip::distance(n,y,cut))<=0.)return;
        clip::section(p,b,n,cut,error);
        if(side==6)for(int i=1;i<= (p.count-1)/2;i++) {
            auto a=p.point[i];
            p.point[i]=p.point[p.count-i];
            p.point[p.count-i]=a;
        }
    }
}

template<class T> struct Measure {
    T volume;
    Vec<T> first;
};

template<class T>
__device__ Measure<T> measure(const Intersection<T>& pair,Vec<T> n,int* error) {
    auto o=anchor(pair,n);
    Measure<T> m{};
    for(int i=0;i<8;i++) {
        Polygon<T> p;
        polygon(pair,n,i,p,error);
        for(int k=2;k<p.count;k++) {
            auto a=p.point[0]-o,b=p.point[k-1]-o,c=p.point[k]-o;
            T v=dot(a,cross(b,c))/6.;
            m.volume=m.volume+v;
            m.first=m.first+(a+b+c)*(.25*v);
        }
    }
    m.first=m.first+o*m.volume;
    return m;
}
} // namespace arborflow::three::sharp::common
