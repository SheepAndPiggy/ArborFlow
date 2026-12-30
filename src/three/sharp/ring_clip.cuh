#pragma once
#include "rings.cuh"
#include "quadrature.cuh"
#include <cfloat>

namespace arborflow::three::sharp::radial {

// An axial plane integrates polar strips; a cylindrical face integrates
// arc times height. Vertical box faces use Cartesian strips. All intervals
// use physical coordinates relative to the centre except the axial one.
enum class Kind { Polar, Arc, Side, Full };
enum class Bound { Radius, X, Y };

template<class T> struct Limit {
    T c;
    Bound type;
    __device__ T at(T x,T y) const {
        return type==Bound::Radius ? c:c/(type==Bound::X?x:y);
    }
};

template<class T> struct Tile {
    Kind kind;
    T a,b,z0,z1;
    Limit<T> lo,hi;
    int face;
    T innerA{},innerB{};
};

template<class T> struct Rect {
    T x0,x1,y0,y1;
    template<class Box>
    __device__ Rect(const Box& b,const Rings<T>& r) {
        auto c=r.centreAtCut();
        x0=b.lo[r.u()]-c[r.u()];x1=b.hi[r.u()]-c[r.u()];
        y0=b.lo[r.v()]-c[r.v()];y1=b.hi[r.v()]-c[r.v()];
    }
    __device__ double near2() const {
        double x=fmax(0.,fmax(value(x0),-value(x1))),y=fmax(0.,fmax(value(y0),-value(y1)));
        return x*x+y*y;
    }
    __device__ double far2() const {
        double x=fmax(fabs(value(x0)),fabs(value(x1))),y=fmax(fabs(value(y0)),fabs(value(y1)));
        return x*x+y*y;
    }
};

__device__ inline double angle(double x,double y) {return atan2(y,x);}
__device__ inline Dual angle(Dual x,Dual y) {
    return {atan2(y.v,x.v),(x.v*y.d-y.v*x.d)/(x.v*x.v+y.v*y.v)};
}
__device__ inline double sine(double t){return sin(t);}
__device__ inline double cosine(double t){return cos(t);}
using arborflow::sine;
using arborflow::cosine;
template<class T> __device__ T minimum(T a,T b) {return value(a)<value(b)?a:b;}
template<class T> __device__ T maximum(T a,T b) {return value(a)>value(b)?a:b;}
__device__ inline double fuzz(double a,double b) {return 16.*DBL_EPSILON*(fabs(a)+fabs(b));}

// Four corners, two circles times eight edge crossings, five fixed
// axis angles. The ordering is constant between contact events.
template<class T> struct Angles {
    T list[25];
    int count=0;
    __device__ void insert(T a) {
        int i=0;
        while(i<count && value(list[i])<value(a))i++;
        if((i<count && fabs(value(list[i])-value(a))<32.*DBL_EPSILON) ||
           (i>0 && fabs(value(list[i-1])-value(a))<32.*DBL_EPSILON))return;
        for(int j=count;j>i;j--)list[j]=list[j-1];
        list[i]=a;++count;
    }
    __device__ void point(T x,T y) {
        if(value(x)==0. && value(y)==0.)return;
        T t=angle(x,y);
        insert(value(t)<0. ? t+2.*pi:t);
    }
    __device__ void edge(T r,T a,T lower,T upper,bool horizontal,int* contact) {
        T z=r*r-a*a;
        if(fabs(value(z))<=fuzz(value(r*r),value(a*a))) {
            if(value(lower)<=0. && value(upper)>=0.)atomicExch(contact,1);
            return;
        }
        if(value(z)<0.)return;
        T s=root(z);
        for(int j=0;j<2;j++) {
            T x=j?s:-s;
            if(value(x)<value(lower) || value(x)>value(upper))continue;
            if(horizontal)point(x,a);
            else point(a,x);
        }
    }
    __device__ void circle(const Rect<T>& b,T r,int* contact) {
        edge(r,b.x0,b.y0,b.y1,false,contact);
        edge(r,b.x1,b.y0,b.y1,false,contact);
        edge(r,b.y0,b.x0,b.x1,true,contact);
        edge(r,b.y1,b.x0,b.x1,true,contact);
    }
};

template<class T> struct Writer {
    Tile<T>* out;
    int face,capacity;
    int* status;
    int count=0;
    bool disjoint=false;
    __device__ void add(Tile<T> a) {
        a.face=face;
        if(out) {
            if(count>=capacity){atomicOr(status,2);return;}
            out[count]=a;
        }
        ++count;
    }
    __device__ void segment(T a,T b,T x,T z0,T z1,Bound type) {
        if(value(b)>value(a))
            add({Kind::Side,a,b,z0,z1,{x,type},{},face});
    }
    __device__ void side(bool alongX,const Rect<T>& b,T inner,T outer,T z0,T z1) {
        T x=alongX?b.y0:b.x0,left=alongX?b.x0:b.y0,right=alongX?b.x1:b.y1;
        Bound type=alongX?Bound::Y:Bound::X;
        T r=outer*outer-x*x,l=inner*inner-x*x;
        if(value(r)<=0.)return;
        T R=root(r);
        left=maximum(left,-R);right=minimum(right,R);
        if(value(l)<=fuzz(value(inner*inner),value(x*x)))segment(left,right,x,z0,z1,type);
        else {
            T L=root(l);
            segment(left,minimum(right,-L),x,z0,z1,type);
            segment(maximum(left,L),right,x,z0,z1,type);
        }
    }
    __device__ void radialLimit(T a,T b,double t,Bound type,Limit<T>& lo,Limit<T>& hi,
                                double& r0,double& r1) {
        T near=t>0.?a:b,far=t>0.?b:a;
        double lower=value(near)/t,upper=value(far)/t;
        if(lower>r0){r0=lower;lo={near,type};}
        if(upper<r1){r1=upper;hi={far,type};}
    }
    // A ray on a box side meets the near and far curves at the same
    // angle, but the two endpoints acquire different angular velocities
    // when the centre moves. Differentiate x=r cos(t) or y=r sin(t)
    // separately at each endpoint. In a common refinement the upper
    // and lower limits may be supplied by different moving boxes.
    __device__ T endpoint(const Rect<T>& b,Limit<T> r,T t) {
        if constexpr(std::is_same_v<T,Dual>) {
            double x=cos(t.v),y=sin(t.v);
            if(fabs(x)<32.*DBL_EPSILON && (b.x0.v==0. || b.x1.v==0.))
                t.d=-(b.x0.v==0.?b.x0.d:b.x1.d)/(value(r.at(x,y))*y);
            if(fabs(y)<32.*DBL_EPSILON && (b.y0.v==0. || b.y1.v==0.))
                t.d=(b.y0.v==0.?b.y0.d:b.y1.d)/(value(r.at(x,y))*x);
        }
        return t;
    }
    // Check connectedness on a whole leaf, not on each of its
    // nonconforming subfaces. A disconnected leaf must be refined.
    __device__ void angular(const Rect<T>& b,T inner,T outer,T z0,T z1,bool arc,bool check=false) {
        if(!arc && b.near2()>=value(inner*inner) && b.far2()<=value(outer*outer)) {
            if(!check)add({Kind::Full,b.x0,b.x1,z0,z1,{b.y0,Bound::Y},{b.y1,Bound::Y},face});
            return;
        }
        Angles<T> points;
        for(int i=0;i<=4;i++)points.insert(T(i*(.5*pi)));
        points.circle(b,outer,status+1);
        if(!arc) {
            points.circle(b,inner,status+1);
            points.point(b.x0,b.y0);points.point(b.x1,b.y0);
            points.point(b.x0,b.y1);points.point(b.x1,b.y1);
        }
        int runs=0;
        bool first=false,last=false;
        for(int j=1;j<points.count;j++) {
            T a=points.list[j-1],end=points.list[j];
            double t=.5*(value(a)+value(end)),x=cos(t),y=sin(t);
            Limit<T> lo{inner,Bound::Radius},hi{outer,Bound::Radius};
            bool active;
            if(arc) {
                double X=value(outer)*x,Y=value(outer)*y;
                active=X>value(b.x0) && X<value(b.x1) && Y>value(b.y0) && Y<value(b.y1);
            } else {
                double r0=value(inner),r1=value(outer);
                radialLimit(b.x0,b.x1,x,Bound::X,lo,hi,r0,r1);
                radialLimit(b.y0,b.y1,y,Bound::Y,lo,hi,r0,r1);
                active=r1>r0;
            }
            if(active && !last)++runs;
            if(j==1)first=active;
            last=active;
            if(!active || check)continue;
            // Bound the change of the denominator on a box-limited
            // ray. Never integrate across a switch in radial limits.
            double h=.25;
            if(!arc) {
                double radius=fmin(value(outer),sqrt(b.far2()));
                if(lo.type!=Bound::Radius)h=fmin(h,.25*fabs(value(lo.c))/radius);
                if(hi.type!=Bound::Radius)h=fmin(h,.25*fabs(value(hi.c))/radius);
            }
            double length=value(end-a);
            if(!(h>0.) || length>h*128.) {atomicOr(status,4);continue;}
            int n=max(1,int(ceil(length/h)));
            T a1=endpoint(b,hi,a),b1=endpoint(b,hi,end);
            T a0=arc?a1:endpoint(b,lo,a),b0=arc?b1:endpoint(b,lo,end);
            for(int k=0;k<n;k++) {
                double f=double(k)/n,g=double(k+1)/n;
                add({arc?Kind::Arc:Kind::Polar,a1+(b1-a1)*f,a1+(b1-a1)*g,
                     z0,z1,lo,hi,face,a0+(b0-a0)*f,a0+(b0-a0)*g});
            }
        }
        if(first && last && runs>1)--runs;
        if(check && runs!=1)disjoint=true;
    }
};

template<class T>
__device__ void curve(Limit<T> r,T a,T b,double u,Vec<T>& point,Vec<T>& derivative) {
    T t=a+(b-a)*u;
    T x=cosine(t),y=sine(t),v=r.at(x,y);
    T dv=r.type==Bound::Radius?T(0.):r.type==Bound::X?v*y/x:-v*x/y;
    point={v*x,v*y,0.};
    derivative=Vec<T>{dv*x-v*y,dv*y+v*x,0.}*(b-a);
}

template<class T>
__device__ SurfacePoint<T> sample(const Tile<T>& a,const Rings<T>& r,Vec<T> normal,int id) {
    int u=r.u(),v=r.v(),z=r.axis;
    Gauss8 i(id&7),j(id>>3);
    T s=a.a+(a.b-a.a)*i.point;
    auto p=r.centreAtCut();
    T w=(a.b-a.a)*(i.w*j.w);
    if(a.kind==Kind::Full) {
        p[u]=p[u]+s;p[v]=p[v]+a.lo.c+(a.hi.c-a.lo.c)*j.point;
        p[z]=a.z0;w=w*(a.hi.c-a.lo.c);
    } else if(a.kind==Kind::Side) {
        p[u]=p[u]+(a.lo.type==Bound::X?a.lo.c:s);
        p[v]=p[v]+(a.lo.type==Bound::Y?a.lo.c:s);
        p[z]=a.z0+(a.z1-a.z0)*j.point;
        w=w*(a.z1-a.z0);
    } else {
        T x=cosine(s),y=sine(s);
        if(a.kind==Kind::Arc) {
            normal={};normal[u]=x;normal[v]=y;
            p[u]=p[u]+a.hi.c*x;p[v]=p[v]+a.hi.c*y;
            p[z]=a.z0+(a.z1-a.z0)*j.point;
            w=w*a.hi.c*(a.z1-a.z0);
        } else {
            Vec<T> lower,upper,dl,du;
            curve(a.lo,a.innerA,a.innerB,i.point,lower,dl);
            curve(a.hi,a.a,a.b,i.point,upper,du);
            auto ray=upper-lower;
            auto pt=lower+ray*j.point,tangent=dl+(du-dl)*j.point;
            p[u]=p[u]+pt.x;p[v]=p[v]+pt.y;p[z]=a.z0;
            w=(ray.x*tangent.y-ray.y*tangent.x)*(i.w*j.w);
        }
    }
    return {p,normal,w};
}
} // namespace arborflow::three::sharp::radial
