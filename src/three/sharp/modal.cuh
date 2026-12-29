#pragma once
#include "groups.cuh"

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
__host__ __device__ constexpr int exponent(int j,bool cubic) {
    return j%3+5*(j/3%3)+25*(j/9+int(cubic && j>=9));
}

template<class T> struct Mass {
    Chart<T> chart;
    T integral[moments];
    // Inverse Cholesky factors on active modes only. A wall has 18
    // free scalar functions. The two 18x18 triangles fit in 378 slots.
    T factor[nodes*(nodes+1)/2];
    int wall;
    bool cubic,rectangular;

    __device__ int first() const {return wall ? 9:0;}
    __device__ int power(int j,int component) const {return exponent(j,cubic && component==2);}
    __device__ T inverse(int row,int col,int component) const {
        if(col<first() || col>row)return T(0.);
        int i=row-first();
        return factor[(cubic && component==2?171:0)+i*(i+1)/2+col-first()];
    }
    __device__ T entry(int i,int j,int component) const {
        return integral[power(i,component)+power(j,component)];
    }
    // Integration weights for mass-orthonormal velocity coefficients.
    __device__ Vec<T> meanTest(int i) const {
        T a=0.,b=0.;
        for(int j=first();j<=i;j++) {
            a=a+inverse(i,j,0)*integral[power(j,0)];
            if(cubic)b=b+inverse(i,j,2)*integral[power(j,2)];
        }
        return {a,a,cubic?b:a};
    }
};

template<class T> struct Space {
    Partition<T> domain;
    const Axes<T>* frame;
    const Mass<T>* mass;
};

template<class T> class ModalSpace {
public:
    // The outer layer index indicates the bulk between the two wall bands.
    // Cells touching a plate always use the local frame, regardless of index.
    Space<T> build(Partition<T> domain,Slab<T> slab,Vec<T> tangent,int bulk,bool cubic);
private:
    gpu::DeviceArray<Mass<T>> mass_;
    gpu::DeviceArray<Axes<T>> frame_;
    gpu::DeviceArray<int> errors_;
};

} // namespace arborflow::three::sharp
