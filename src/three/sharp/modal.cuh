#pragma once
#include "groups.cuh"
#include <cstdint>

namespace arborflow::three::sharp {

// Vector components are expressed in an orthonormal material frame.
// Polynomial axes can still be Cartesian in the outer mesh.
template<class T> struct Axes {
    Vec<T> e[3];
    __device__ Vec<T> project(Vec<T> v) const {
        return {dot(e[0],v),dot(e[1],v),dot(e[2],v)};
    }
    __device__ Vec<T> world(Vec<T> u) const {return e[0]*u.x+e[1]*u.y+e[2]*u.z;}
};

template<class T> struct Chart {
    Vec<T> origin;
    Axes<T> grad;
    __device__ Vec<T> local(Vec<T> x) const {return grad.project(x-origin);}
};

// Moments of the physical aggregate. Powers are at most (4,4,6)
// because the first-layer normal component may be cubic.
constexpr int moments=5*5*7;
// The product of two lifted cubics has transverse degree <= 10.
// Outside the 5 x 7 table, 21 powers have x>=5 and 7 have z>=7.
constexpr int extraMoments=(21+7)*5;
// Field downloads copy the entire aligned record, including this tag.
enum class RingBand : std::uint64_t { Quadratic, TangentialCubic };
// Linear continuation of tangent and normal. The squared length of
// either direction is r^2/R^2 = 1 + 4*a*chi.
template<class T> struct CylinderFrame {
    Axes<T> unit; // tangent, axis, into-fluid normal at chart origin
    T turn;
    static constexpr int stride=7*5*3, count=9*stride;
    T integral[count]; // chi^1 ... chi^9 times x^i y^j z^k, i<=6, j<=4, k<=2
    T inverse[2][nodes*(nodes+1)/2];
    __device__ Axes<T> at(T c,T d) const {
        auto t=unit.e[0],n=unit.e[2];
        return {{t*c-n*d,unit.e[1],n*c+t*d}};
    }
};
template<class T> struct WallMap {
    Axes<T> map,dx,dz;
};
template<class T> struct CurvedWall {
    T a,b;
    CylinderFrame<T>* frame;
    RingBand band=RingBand::Quadratic;
    __device__ bool enriched() const {return band==RingBand::TangentialCubic;}
    __device__ bool tangentialCubic() const {return frame || enriched();}
    // P3 in the tangent-normal plane without the pure cubic normal
    // mode. Reuse x^2 chi^2 for x^3, retaining three axial modes.
    __device__ bool cubicTrace(int i) const {return tangentialCubic() && i>=18 && i%3==2;}
    __device__ int surfaceOrder(int i) const {return cubicTrace(i)?3:i%3;}
    __device__ int radialOrder(int i) const {return cubicTrace(i)?0:i/9;}
    __device__ T factor(Vec<T> p) const {return p.z*(1.+a*p.z)+b*p.x*p.x;}
    __device__ bool active() const {return value(a)!=0.;}
    __device__ bool skipsConstant() const {return active() && !tangentialCubic();}
    // Columns are chi*T, chi*axis, chi^2*N. Both the trial and
    // adjoint maps need the derivatives of the rotating directions.
    __device__ WallMap<T> mapping(Vec<T> p) const {
        T h=factor(p),x=2.*b*p.x,z=1.+2.*a*p.z,d=frame->turn;
        auto m=frame->at(z,d*p.x);
        auto t=m.e[0],e=m.e[1],n=m.e[2];
        auto t0=frame->unit.e[0],n0=frame->unit.e[2];
        return {{{t*h,e*h,n*(h*h)}},
                {{t*x-n0*(d*h),e*x,n*(2.*h*x)+t0*(d*h*h)}},
                {{t*z+t0*(2.*a*h),e*z,n*(2.*h*z)+n0*(2.*a*h*h)}}};
    }
};
__host__ __device__ constexpr int exponent(int j,bool cubic) {
    return j%3+5*(j/3%3)+25*(j/9+int(cubic && j>=9));
}

template<class T> struct Mass {
    Chart<T> chart;
    T integral[moments];
    // The planar or scalar lift leaves 18 active scalar functions.
    // For a rotating frame this holds the first of three 27x27 factors.
    T factor[nodes*(nodes+1)/2];
    int wall;
    bool cubic,rectangular;
    CurvedWall<T> lift;
    T* extra;

    __device__ int first() const {return wall && !lift.tangentialCubic() ? 9:0;}
    __device__ int power(int j,int component) const {return exponent(j,cubic && component==2);}
    __device__ T* triangle(int component) {
        if(lift.frame)return component?lift.frame->inverse[component-1]:factor;
        return factor+(cubic && component==2?171:0);
    }
    __device__ T inverse(int row,int col,int component) const {
        if(col<first() || col>row)return T(0.);
        int i=row-first();
        int k=i*(i+1)/2+col-first();
        if(lift.frame)return component?lift.frame->inverse[component-1][k]:factor[k];
        return factor[(cubic && component==2?171:0)+k];
    }
    __device__ T raw(int x,int y,int z) const {
        if(x<5 && z<7)return integral[x+5*y+25*z];
        // x = 5..10 has 6,5,...,1 admissible z powers. At z = 7,8
        // the remaining powers are respectively x = 0..3 and 0..2.
        int pair=x>=5 ? (x-5)*(18-x)/2+z:(z==7?21:25)+x;
        return extra[5*pair+y];
    }
    // On a cylindrical wall replace one normal factor z by
    // chi = z + a*z^2 + b*x^2. Pressure still uses affine coordinates.
    __device__ T testMoment(int i,int component,int add=0) const {
        if(!extra)return integral[power(i,component)+add];
        if(i<first())return T(0.);
        int x=lift.surfaceOrder(i)+add%5,y=i/3%3+add/5%5,z=lift.radialOrder(i)+add/25;
        if(!wall)return raw(x,y,z);
        z+=int(lift.enriched());
        return raw(x,y,z)+lift.a*raw(x,y,z+1)+lift.b*raw(x+2,y,z-1);
    }
    __device__ T entry(int i,int j,int component) const {
        if(lift.frame) {
            constexpr int step=CylinderFrame<T>::stride;
            int k=lift.surfaceOrder(i)+lift.surfaceOrder(j)+7*(i/3%3+j/3%3)
                  +step*(lift.radialOrder(i)+lift.radialOrder(j));
            auto m=lift.frame->integral+k+(component==2?3:1)*step;
            return m[0]+(component==1?T(0.):4.*lift.a*m[step]);
        }
        if(!extra)return integral[power(i,component)+power(j,component)];
        if(i<first() || j<first())return T(0.);
        int x=lift.surfaceOrder(i)+lift.surfaceOrder(j),y=i/3%3+j/3%3;
        int z=lift.radialOrder(i)+lift.radialOrder(j);
        if(!wall)return raw(x,y,z);
        z+=2*int(lift.enriched());
        T a=lift.a,b=lift.b;
        return raw(x,y,z)+2.*a*raw(x,y,z+1)+2.*b*raw(x+2,y,z-1)
               +a*a*raw(x,y,z+2)+2.*a*b*raw(x+2,y,z)+b*b*raw(x+4,y,z-2);
    }
    // Integrated columns of the vector test multiplied by one pressure
    // derivative monomial. The transpose acts on weak sources.
    __device__ Axes<T> momentMap(int i,int add=0) const {
        auto& f=*lift.frame;
        constexpr int step=CylinderFrame<T>::stride;
        int k=lift.surfaceOrder(i)+add%5+7*(i/3%3+add/5%5)+35*(add/25)+step*lift.radialOrder(i);
        auto m=f.integral+k;
        auto t=f.unit.e[0],n=f.unit.e[2];
        return {{t*(m[0]+2.*lift.a*m[35])-n*(f.turn*m[1]),f.unit.e[1]*m[0],
                 n*(m[step]+2.*lift.a*m[step+35])+t*(f.turn*m[step+1])}};
    }
    __device__ Vec<T> testSource(int i,Vec<T> f,int add=0) const {
        if(lift.frame)return momentMap(i,add).project(f);
        T t=testMoment(i,0,add);
        return {t*f.x,t*f.y,testMoment(i,2,add)*f.z};
    }
    __device__ Vec<T> integralAction(int i,Vec<T> coefficient) const {
        return lift.frame ? momentMap(i).world(coefficient):testSource(i,coefficient);
    }
    // Integration weights for mass-orthonormal velocity coefficients.
    __device__ Vec<T> meanTest(int i) const {
        T a=0.,b=0.;
        for(int j=first();j<=i;j++) {
            a=a+inverse(i,j,0)*testMoment(j,0);
            if(cubic)b=b+inverse(i,j,2)*integral[power(j,2)];
        }
        return {a,a,cubic?b:a};
    }
};

template<class T> struct Space {
    Partition<T> domain;
    const Axes<T>* frame;
    const Mass<T>* mass;
    bool rotating=false;
};

template<class T> class ModalSpace {
public:
    // The outer layer index indicates the bulk between the two wall bands.
    // Cells touching a plate always use the local frame, regardless of index.
    Space<T> build(Partition<T> domain,Slab<T> slab,Vec<T> tangent,int bulk,bool cubic);
    Space<T> build(Partition<T> domain,Rings<T> geometry,int bulk,bool rotating=false,
                   RingBand band=RingBand::Quadratic);
private:
    Space<T> finish(Partition<T> part);
    gpu::DeviceArray<Mass<T>> mass_;
    gpu::DeviceArray<T> extra_;
    gpu::DeviceArray<CylinderFrame<T>> cylinders_;
    gpu::DeviceArray<Axes<T>> frame_;
    gpu::DeviceArray<int> errors_;
};

} // namespace arborflow::three::sharp
