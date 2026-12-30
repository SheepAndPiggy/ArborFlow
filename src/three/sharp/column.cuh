#pragma once
#include "weak.cuh"

namespace arborflow::three::sharp::weak {

// Sum factorization of a stack over one cross-section quadrature site.
// The other two coordinates and test powers are constant along the
// generator. Source includes differentiation of the axial test factor.
template<class T> struct Column {
    T x,y;
    Vec<T> source[3],first[3],second[3];

    __device__ void add(const Term<T>& q,int axis) {
        int a=(axis+1)%3,b=(axis+2)%3;
        auto xi=q.x;
        xi.z=q.velocityZ;
        x=xi[a];y=xi[b];
        T z=xi[axis];
        auto da=q.flux[a],db=q.flux[b],dz=q.flux[axis];
        #pragma unroll
        for(int j=0;j<3;j++) {
            T p=power(z,j);
            source[j]=source[j]+q.source*p+dz*derivative(z,j);
            first[j]=first[j]+da*p;
            second[j]=second[j]+db*p;
        }
    }
};

template<class T> struct Stack {
    Column<T> sample[nq];
    Vec<T> mean[nq];

    __device__ void add(Sum<T>& sum,const Column<T>& q,Vec<T> average,
                        int axis,const CurvedWall<T>& lift) {
        int i=threadIdx.x,k=i%32;
        sample[i]=q;
        mean[i]=average;
        __syncthreads();
        if(k<nodes) {
            Vec<int> order{lift.surfaceOrder(k),k/3%3,lift.radialOrder(k)-int(lift.skipsConstant() && k>=9)};
            int a=order[(axis+1)%3],b=order[(axis+2)%3],d=order[axis];
            #pragma unroll 1
            for(int j=i-k;j<i-k+32;j++) {
                auto& u=sample[j];
                T x=power(u.x,a),y=power(u.y,b);
                sum.v=sum.v+u.source[d]*(x*y)+u.first[d]*(derivative(u.x,a)*y)
                           +u.second[d]*(x*derivative(u.y,b));
            }
        }
        if(k==nodes)for(int j=i-k;j<i-k+32;j++)sum.v=sum.v+mean[j];
        __syncthreads();
    }
};

} // namespace arborflow::three::sharp::weak
