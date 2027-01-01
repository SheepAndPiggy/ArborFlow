#pragma once
#include "fixture.cuh"
#include "three/sharp/tip_advance.cuh"

namespace sharp_test {
using arborflow::Dual;
struct Defect {double div,linear,work;};

// Reconstruct the pressure tests separately from the Schur factors.
// These cases have homogeneous prescribed normal velocity in the frame.
template<class T>
Defect constraints(TipView<T> view,const std::vector<Vec<T>>& velocity) {
    auto op=view.op;
    auto s=op.space;
    auto& part=s.domain;
    auto& m=part.mesh;
    gpu::DeviceArray<T> div(part.count*np);
    divergence(op,view.regular,div.data());
    double defect=0.,linear=0.,power=0.;
    for(Dual x:div.download()){defect+=x.v*x.v;linear+=x.d*x.d;}
    gpu::DeviceArray<weak::Moments<T>> tmp(2*m.faceCount);
    gpu::DeviceArray<Vec<T>> g(part.count*nodes);
    tmp.fillBytes(0);
    for(int k=0;k<tipCount;k++) {
        edge::Probe<T> probe{view.tip,k,nullptr};
        edge::pressureMoments<<<2*m.faceCount,weak::nq,weak::nq*sizeof(weak::Term<T>)>>>(s,probe,tmp.data());
        weak::collect<<<part.count,32,32*sizeof(Vec<T>)>>>(s,tmp.data(),g.data(),div.data(),np);
        auto coefficients=g.download();
        double work=0.,dwork=0.;
        for(std::size_t i=0;i<velocity.size();i++)for(int j=0;j<3;j++) {
            Dual a=coefficients[i][j],b=velocity[i][j];
            work+=a.v*b.v;
            dwork+=a.v*b.d+a.d*b.v;
        }
        power=std::max(power,std::abs(work)+std::abs(dwork));
    }
    return {sqrt(defect),sqrt(linear),power};
}
} // namespace sharp_test
