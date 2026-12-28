#pragma once
#include "check.hpp"
#include <arborflow/three/solver.cuh>
#include <DeviceArray.hpp>

namespace arborflow::three {
template<class T> SurfaceLoad<T> readIntegral(Solver<T>& solver) {
    auto view=solver.surfaceLoad();
    SurfaceLoad<T> result;
    gpu::check(cudaMemcpy(&result,view.total,sizeof(result),cudaMemcpyDeviceToHost),"surface loads");
    std::cout<<"facets="<<view.count<<" coverage="<<result.coverage<<" valid="<<result.valid<<'\n';
    return result;
}

inline void checkIntegral(const SurfaceLoad<Dual>& ad,const SurfaceLoad<double>& lo,
                          const SurfaceLoad<double>& hi,double h) {
    require(ad.valid && lo.valid && hi.valid,"incomplete surface samples");
    auto compare=[h](Tangent q,Point a,Point b) {
        double norm=0,error=0;
        for(int j=0;j<3;j++) {
            double fd=(b[j]-a[j])/(2*h);
            norm+=fd*fd;
            error+=std::pow(fd-q[j].d,2);
        }
        return std::sqrt(error/norm);
    };
    double p=compare(ad.pressureForce,lo.pressureForce,hi.pressureForce);
    double v=compare(ad.viscousForce,lo.viscousForce,hi.viscousForce);
    double m=compare(ad.moment,lo.moment,hi.moment);
    std::cout<<"surface FD pressure="<<p<<" viscous="<<v<<" moment="<<m<<'\n';
    require(p<1.e-4 && v<1.e-4 && m<1.e-4,"instantaneous facet load derivative");
    closeTo(ad.area.d,(hi.area-lo.area)/(2*h),1e-8,"area derivative");
}
} // namespace arborflow::three
