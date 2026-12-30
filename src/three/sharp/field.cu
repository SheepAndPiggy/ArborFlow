#include "field.cuh"

namespace arborflow::three::sharp {
namespace {
__device__ double filter(double volume) {
    double h=cbrt(volume);
    return h*h;
}
__device__ Dual filter(Dual volume) {
    double h=cbrt(volume.v);
    return {h*h,(2./3.)*volume.d/h};
}
template<class T>
__global__ void expand(Space<T> s,const Vec<T>* u,Field<T>* field) {
    int c=blockIdx.x,i=threadIdx.x;
    auto& a=s.mass[c];
    auto& m=s.domain;
    auto& group=m.groups[c];
    auto& out=field[c];
    if(i<nodes) {
        Vec<T> v{};
        if(i>=a.first())for(int j=i;j<nodes;j++) {
            auto q=u[c*nodes+j];
            T b=a.inverse(j,i,0);
            v=v+Vec<T>{b*q.x,(a.lift.frame?a.inverse(j,i,1):b)*q.y,a.inverse(j,i,2)*q.z};
        }
        out.coefficient[i]=v;
    }
    __syncwarp();
    if(i<3) {
        T sum=0.;
        for(int j=a.first();j<nodes;j++)
            sum=sum+a.integralAction(j,out.coefficient[j])[i];
        out.mean[i]=sum/group.volume;
    }
    if(i==3) {
        out.lift=a.lift;
        T area=0.;
        for(int j=0;j<group.count;j++) {
            auto& cell=m.mesh.cells[m.member[group.first+j]];
            for(int k=0;k<cell.count;k++) {
                int id=cell.face[k],peer=m.other(c,id);
                if(peer==-2)continue;
                area=area+m.mesh.faces[abs(id)-1].area*(peer<0 ? 1.:.5);
            }
        }
        out.penalty=(a.cubic ? 16.:9.)*area/group.volume;
        out.filter2=filter(group.volume);
    }
}
}
template<class T>
void reconstruct(Space<T> s,const Vec<T>* u,Field<T>* f) {
    expand<<<s.domain.count,32>>>(s,u,f);
    gpu::check(cudaGetLastError(),"sharp velocity coefficients");
}
template void reconstruct(Space<double>,const Point*,Field<double>*);
template void reconstruct(Space<Dual>,const Tangent*,Field<Dual>*);
} // namespace arborflow::three::sharp
