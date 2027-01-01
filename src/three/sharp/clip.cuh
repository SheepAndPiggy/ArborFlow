#pragma once
#include "slab.cuh"
#include <cfloat>

namespace arborflow::three::sharp::clip {

// The three dot products (planning, clipping, section) must make the
// same contact decision. Classify only within a floating-point error
// bound, never a fraction of h. Axis-aligned comparisons need no band.
template<class T>
__device__ double uncertainty(Vec<T> n,Vec<T> p,T cut) {
    if((value(n.x)!=0.)+(value(n.y)!=0.)+(value(n.z)!=0.)==1)return 0.;
    double scale=fabs(value(cut));
    for(int i=0;i<3;i++)scale+=fabs(value(n[i])*value(p[i]));
    return 4*DBL_EPSILON*scale;
}

template<class T>
__device__ T distance(Vec<T> n,Vec<T> p,T cut) {
    T d=dot(n,p)-cut;
    return fabs(value(d))<=uncertainty(n,p,cut) ? T(0.):d;
}

template<class T,class Box>
__device__ Vec<T> corner(const Box& b,int id) {
    Vec<T> v;
    for(int a=0;a<3;a++)v[a]=(id>>a)&1 ? b.hi[a] : b.lo[a];
    return v;
}

template<class T,class Box>
__device__ void extremes(const Box& b,Vec<T> n,Vec<T>& lo,Vec<T>& hi) {
    int low=(value(n.x)<0)+2*(value(n.y)<0)+4*(value(n.z)<0);
    lo=corner<T>(b,low);
    hi=corner<T>(b,low^7);
}

// Only strict crossings are interpolated. Evaluate from the nearer end
// to keep the displacement small when the cut nearly meets a vertex.
template<class T>
__device__ Vec<T> crossing(Vec<T> a,Vec<T> b,T da,T db) {
    if(fabs(value(da))<=fabs(value(db)))return a+(b-a)*(da/(da-db));
    return b+(a-b)*(db/(db-da));
}

template<class T>
__device__ bool opposite(T a,T b) {
    return (value(a)<0 && value(b)>0) || (value(a)>0 && value(b)<0);
}

template<class T>
__device__ void append(Polygon<T>& p,Vec<T> x,int* error) {
    if(p.count==Polygon<T>::capacity) {atomicOr(error,1);return;}
    p.point[p.count++]=x;
}

// Clip the polygon against sign*(n.x-d)>=0, retaining a closed boundary.
template<class T>
__device__ void half(const Polygon<T>& in,Polygon<T>& out,Vec<T> n,T d,int sign,int* error) {
    out.count=0;
    for(int i=0;i<in.count;i++) {
        auto x=in.point[i],y=in.point[i+1==in.count ? 0:i+1];
        T a=distance(n,x,d),b=distance(n,y,d);
        if(value(a)*sign>=0)append(out,x,error);
        if(opposite(a,b))append(out,crossing(x,y,a,b),error);
    }
}

template<class T,class Box>
__device__ void rectangle(Polygon<T>& p,const Box& b,int axis,int sign) {
    int j=(axis+(sign>0?1:2))%3,k=3-axis-j;
    p.count=4;
    p.point[0]=corner<T>(b,0);
    p.point[1]=corner<T>(b,1<<j);
    p.point[2]=corner<T>(b,(1<<j)|(1<<k));
    p.point[3]=corner<T>(b,1<<k);
}

template<class T>
__device__ void strip(const Polygon<T>& src,Polygon<T>& dst,Vec<T> t,T a,T b,int part,int* error) {
    if(!part)half(src,dst,t,a,-1,error);
    else if(part==2)half(src,dst,t,b,1,error);
    else {
        Polygon<T> tmp;
        half(src,tmp,t,a,1,error);
        half(tmp,dst,t,b,-1,error);
    }
}

// Build a convex section by enumerating each vertex and edge exactly once.
// Sort on the best-conditioned coordinate projection. Ordering is discrete,
// while coordinates, areas and volume moments retain their tangents.
template<class T,class Box>
__device__ void section(Polygon<T>& p,const Box& b,Vec<T> n,T d,int* error) {
    p.count=0;
    for(int i=0;i<8;i++) {
        auto x=corner<T>(b,i);
        T a=distance(n,x,d);
        if(value(a)==0)append(p,x,error);
        for(int j=0;j<3;j++)if(!(i&(1<<j))) {
            auto y=corner<T>(b,i|(1<<j));
            T r=distance(n,y,d);
            if(opposite(a,r))append(p,crossing(x,y,a,r),error);
        }
    }
    if(p.count<3) {atomicOr(error,2);return;}
    int axis=0;
    for(int i=1;i<3;i++)if(fabs(value(n[i]))>fabs(value(n[axis])))axis=i;
    int j=(axis+(value(n[axis])>0 ? 1:2))%3,k=3-axis-j;
    Point mean{};
    for(int i=0;i<p.count;i++)mean=mean+value(p.point[i]-p.point[0]);
    mean=mean*(1./p.count);
    auto origin=p.point[0];
    double angle[Polygon<T>::capacity];
    for(int i=0;i<p.count;i++) {
        auto x=p.point[i];
        auto diff=value(x-origin)-mean;
        double a=atan2(diff[k],diff[j]);
        int q=i;
        while(q && angle[q-1]>a) {
            angle[q]=angle[q-1];
            p.point[q]=p.point[q-1];
            --q;
        }
        angle[q]=a;
        p.point[q]=x;
    }
}

template<class T>
__device__ T measure(const Polygon<T>& p,Vec<T> n,Vec<T>& centre,int* error) {
    if(p.count<3) {atomicOr(error,4);return T(0);}
    auto base=p.point[0];
    Vec<T> moment{};
    T area=0.;
    for(int i=2;i<p.count;i++) {
        auto a=p.point[i-1]-base,b=p.point[i]-base;
        T w=.5*dot(cross(a,b),n);
        if(value(w)<0)atomicOr(error,8);
        area=area+w;
        moment=moment+(a+b)*w;
    }
    if(!(value(area)>0.) || !isfinite(value(area)) || !isfinite(tangent(area))) {
        atomicOr(error,16);return T(0);
    }
    centre=base+moment*(1./(3.*area));
    return area;
}
template<class T>
__device__ void attach(Piece<T>& cell,int c,int id,bool right,const Facet<T>* faces,
                       Vec<T> origin,int* error) {
    auto& f=faces[id];
    if((right?f.right:f.left)!=c || cell.count==Piece<T>::capacity) {atomicOr(error,64);return;}
    cell.face[cell.count++]=right ? -id-1 : id+1;
    auto offset=f.centre-origin;
    if(right)offset=offset-Vec<T>{f.shift.x,f.shift.y,f.shift.z};
    T distance=dot(offset,f.normal)*(right?-1.:1.);
    T v=f.area*distance/3.;
    cell.volume=cell.volume+v;
    cell.centre=cell.centre+offset*(.75*v);
}

} // namespace arborflow::three::sharp::clip
