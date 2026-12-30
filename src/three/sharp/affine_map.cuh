#pragma once
#include "modal.cuh"
#include "three/les.cuh"

namespace arborflow::three::sharp {

// x = centre + shift + F (X - centre). Columns of F, Fdot and Fddot
// are in world coordinates. The generator direction stays periodic.
template<class T> struct AffinePose {
    Axes<T> F,Fdot,Fddot;
    Vec<T> shift,velocity,acceleration;
};

template<class T> struct AffineStage {
    AffinePose<T> pose;
    Vec<T> centre;
    Axes<T> inverse;
    Symmetric<T> metric;

    __device__ Vec<T> position(Vec<T> X) const {
        return centre+pose.shift+pose.F.world(X-centre);
    }
    __device__ Vec<T> gridVelocity(Vec<T> X) const {
        return pose.velocity+pose.Fdot.world(X-centre);
    }
    __device__ Vec<T> velocity(Vec<T> X,Vec<T> v) const {
        return gridVelocity(X)+pose.F.world(v);
    }
    __device__ Vec<T> relative(Vec<T> X,Vec<T> u) const {
        return inverse.world(u-gridVelocity(X));
    }
    __device__ Vec<T> force(Vec<T> X,Vec<T> f) const {
        return inverse.world(f-pose.acceleration-pose.Fddot.world(X-centre));
    }
    __device__ Vec<T> connection(Vec<T> v) const {
        // One Fdot*v from differentiating the velocity basis and one
        // from advection through the spatially varying grid velocity.
        return inverse.world(pose.Fdot.world(v))*2.;
    }
    __device__ three::Gradient<T> gradient(const three::Gradient<T>& g) const {
        three::Gradient<T> result;
        for(int j=0;j<3;j++) {
            auto p=inverse.e[j];
            result.col[j]=pose.Fdot.world(p)+pose.F.world(g.col[0]*p.x+g.col[1]*p.y+g.col[2]*p.z);
        }
        return result;
    }
    __device__ Vec<T> conormal(Vec<T> n) const {return inverse.project(n);}
    __device__ Vec<T> weighted(Vec<T> n) const {return inverse.world(conormal(n));}
};

namespace affine {
template<class Data>
inline constexpr bool active=requires(const Data& d) {d.affineMap(0.);};

template<class T,class Data>
__device__ const AffineStage<T>* stage(const Data& data,double time) {
    if constexpr(active<Data>)return data.affineMap(time);
    else return nullptr;
}

// Only homogeneous no-slip relative data are allowed on the two walls.
// Inputs to the user callbacks are reference positions. Their vector
// outputs are absolute velocities and body forces in the world frame.
template<class T,class Data> struct Pullback {
    Data data;
    const AffineStage<T>* samples;
    double start,end;
    __host__ __device__ const AffineStage<T>* affineMap(double time) const {
        return samples+(time==start?0:time==end?1:2);
    }
    __device__ Vec<T> velocity(Vec<T> X,double time) const {
        return affineMap(time)->relative(X,data.velocity(X,time));
    }
    __device__ Vec<T> force(Vec<T> X,double time) const {
        return affineMap(time)->force(X,data.force(X,time));
    }
    __device__ Vec<T> rate(Vec<T>,double) const {return {};}
};
} // namespace affine
} // namespace arborflow::three::sharp
