#pragma once
#include "modal.cuh"
#include "three/les.cuh"

namespace arborflow::three::sharp {

// All vector and derivative components are in the same material frame,
// including those on the outer cells whose polynomial axes differ.
template<class T> struct Field {
    Vec<T> coefficient[nodes];
    Vec<T> mean;
    T filter2,penalty;
    CurvedWall<T> lift;
};

template<class T> struct Sample {
    Vec<T> u;
    three::Gradient<T> grad;
};

template<class T>
__device__ Axes<T> directions(const Chart<T>& a,const Axes<T>& frame) {
    return {{frame.project(a.grad.e[0]),frame.project(a.grad.e[1]),frame.project(a.grad.e[2])}};
}

// Pressure in the same chart as the velocity. The three dependent
// terms use slopes measured at the physical centroid m.
template<class T>
__device__ T pressureValue(const T* p,Vec<T> x,Vec<T> q,Vec<T> m) {
    return p[0]+p[1]*x.x+x.y*(p[2]+p[3]*x.x)
           +x.z*(p[4]+p[5]*x.x+x.y*(p[6]+p[7]*x.x))
           +q.x*x.x*(x.x-2.*m.x)+q.y*x.y*(x.y-2.*m.y)+q.z*x.z*(x.z-2.*m.z);
}

template<class T>
__device__ Vec<T> pressureGradient(const T* p,Vec<T> x,const Axes<T>& d,Vec<T> q,Vec<T> m) {
    return d.e[0]*(p[1]+p[3]*x.y+x.z*(p[5]+p[7]*x.y)+2.*q.x*(x.x-m.x))
          +d.e[1]*(p[2]+p[3]*x.x+x.z*(p[6]+p[7]*x.x)+2.*q.y*(x.y-m.y))
          +d.e[2]*(p[4]+p[5]*x.x+x.y*(p[6]+p[7]*x.x)+2.*q.z*(x.z-m.z));
}

// Tensor Horner interpolation with derivatives. The extra factor s on
// the active wall-normal coefficients gives s^2 and s^3, including its
// derivative at points away from the wall.
template<class T>
__device__ Sample<T> evaluate(const Field<T>& f,Vec<T> x,const Axes<T>& d,bool cubic) {
    Vec<T> u{},dx{},dy{},dz{};
    T z=f.lift.frame?f.lift.factor(x):x.z;
    #pragma unroll 1
    for(int k=2;k>=int(f.lift.skipsConstant());k--) {
        Vec<T> p{},px{},py{};
        #pragma unroll
        for(int j=2;j>=0;j--) {
            auto a=f.coefficient+9*k+3*j;
            auto sq=f.lift.tangentialCubic() && k==2 ? Vec<T>{}:a[2]*x.x;
            Vec<T> r=a[1]+sq;
            auto rx=r+sq;
            if(f.lift.tangentialCubic() && k==0) {
                auto extra=a[20]*(x.x*x.x);
                r=r+extra;
                rx=rx+extra*3.;
            }
            py=p+py*x.y;
            p=a[0]+r*x.x+p*x.y;
            px=rx+px*x.y;
        }
        dz=u+dz*z;
        u=p+u*z;
        dx=px+dx*z;
        dy=py+dy*z;
    }
    if(f.lift.frame) {
        auto w=f.lift.mapping(x);
        dx=dx+dz*(2.*f.lift.b*x.x);
        dz=dz*(1.+2.*f.lift.a*x.z);
        dx=w.map.world(dx)+w.dx.world(u);
        dy=w.map.world(dy);
        dz=w.map.world(dz)+w.dz.world(u);
        u=w.map.world(u);
    } else if(f.lift.active()) {
        auto w=f.lift;
        T h=w.factor(x);
        dx=dx*h+u*(2.*w.b*x.x);
        dy=dy*h;
        dz=dz*h+u*(1.+2.*w.a*x.z);
        u=u*h;
    } else if(cubic) {
        dz.z=u.z+x.z*dz.z;
        u.z=u.z*x.z;dx.z=dx.z*x.z;dy.z=dy.z*x.z;
    }
    Sample<T> s{u,{}};
    #pragma unroll
    for(int i=0;i<3;i++)s.grad.col[i]=dx*d.e[0][i]+dy*d.e[1][i]+dz*d.e[2][i];
    return s;
}

// Applies L^{-T}. The inactive wall modes are exactly zero.
template<class T>
void reconstruct(Space<T> space,const Vec<T>* u,Field<T>* field);

} // namespace arborflow::three::sharp
