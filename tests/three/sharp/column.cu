#include "ring_fixture.cuh"
#include "three/sharp/momentum.cuh"
#include "check.hpp"
#include <chrono>
#include <iomanip>
#include <type_traits>

using namespace sharp_test;
using arborflow::Dual;
namespace {
// Exercise all gradient components and a nonconstant body force. A
// pressure projection could hide discrepancies, so compare before it.
template<class T> struct Source {
    __device__ Vec<T> force(Vec<T> x,double) const {
        return {x.x*x.y,x.y*x.z,x.z*x.x};
    }
};

template<class T>
__global__ void initialize(Space<T> space,Vec<T>* u) {
    int c=blockIdx.x,k=threadIdx.x;
    if(k>=nodes)return;
    int i=c*nodes+k;
    auto scale=k<space.mass[c].first()?T(0.):.01*root(space.domain.groups[c].volume);
    u[i]=Vec<T>{sin(.7*i),cos(.95*i),sin(.17*i)}*scale;
}

template<bool columns,class T>
std::vector<Vec<T>> integrate(Space<T> space,const Field<T>* field,int repeats) {
    int n=space.domain.count,faces=space.domain.mesh.faceCount;
    gpu::DeviceArray<weak::Moments<T>> raw(2ull*faces);
    gpu::DeviceArray<Vec<T>> result(n*nodes);
    gpu::DeviceArray<T> bc(n*np);
    constexpr auto bytes=columns?sizeof(weak::Stack<T>):weak::nq*sizeof(weak::Term<T>);
    auto launch=[&]() {
        weak::volume<false,columns><<<2*faces,weak::nq,bytes>>>(space,field,Transport<T>{.0012,.5},
            Source<T>{},.1,raw.data(),true,static_cast<Vec<T>*>(nullptr));
    };
    launch();
    gpu::check(cudaDeviceSynchronize(),"column warmup");
    if(repeats) {
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        for(int i=0;i<repeats;i++)launch();
        gpu::check(cudaDeviceSynchronize(),"column repetitions");
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        std::cout<<(columns?" column_ms=":" direct_ms=")<<ms/repeats;
    }
    weak::collect<<<n,32,32*sizeof(Vec<T>)>>>(space,raw.data(),result.data(),bc.data(),np);
    gpu::check(cudaGetLastError(),"column collection");
    return result.download();
}

template<class T>
void compare(int axis,bool frame,T x,T y,const std::vector<T>& radii,int repeats,RingBand band) {
    RingSpace<T> grid(8,axis,x,y,radii,true,3,.35,frame,false,band);
    auto s=grid.s;
    int n=s.domain.count;
    gpu::DeviceArray<Vec<T>> u(n*nodes);
    gpu::DeviceArray<Field<T>> field(n);
    initialize<<<n,32>>>(s,u.data());
    reconstruct(s,u.data(),field.data());
    std::cout<<"axis="<<axis<<" frame="<<frame<<" cubic="<<(band==RingBand::TangentialCubic)<<" groups="<<n;
    auto a=integrate<false>(s,field.data(),repeats);
    auto b=integrate<true>(s,field.data(),repeats);
    double error=0.,norm=0.,dError=0.,dNorm=0.;
    for(int i=0;i<n*nodes;i++)for(int j=0;j<3;j++) {
        Dual f=a[i][j],g=b[i][j];
        error+=(f.v-g.v)*(f.v-g.v);norm+=f.v*f.v;
        dError+=(f.d-g.d)*(f.d-g.d);dNorm+=f.d*f.d;
    }
    std::cout<<" relative="<<sqrt(error/norm);
    if constexpr(std::is_same_v<T,Dual>) {
        std::cout<<" tangent="<<sqrt(dError/dNorm);
        require(dNorm>0. && dError<1.e-18*dNorm,"axial quadrature derivative");
    }
    std::cout<<'\n';
    require(norm>0. && error<1.e-20*norm,"axial quadrature result");
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(10);
    for(auto band:{RingBand::Quadratic,RingBand::TangentialCubic})
    for(bool frame:{false,true})for(int axis=0;axis<3;axis++) {
        compare<double>(axis,frame,.49,.503,{.1871,.224,.261,.32,.361,.421},argc>1?20:0,band);
        compare<Dual>(axis,frame,{.49,.12},{.503,-.07},
                      {{.1871,.04},{.224,-.02},{.261,.014},{.32,.009},{.361,.03},{.421,-.03}},0,band);
    }
}
