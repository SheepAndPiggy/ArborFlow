#include "hill_les.cuh"
#include "check.hpp"
#include <vector>

using namespace arborflow::three;

int main() try {
    // Average an affine sequence over five span locations and several
    // snapshots. Reset on a one-sample window without reallocating.
    constexpr int n=5;
    gpu::DeviceArray<Point> input(n*hill::profiles);
    gpu::DeviceArray<hill::Row> data(n*hill::samples),wall(hill::samples);
    gpu::DeviceArray<hill::ProfileMean> station(hill::profiles);
    gpu::DeviceArray<hill::Drive> force(1),avg(1);
    std::vector<Point> v(input.size());
    std::vector<hill::Row> a(data.size());
    for(int count:{3,1}) {
        double base=count==3 ? .25 : -1.;
        for(int j=0;j<count;j++) {
            for(int i=0;i<int(v.size());i++) {
                double x=base+2*j+i/hill::profiles+.001*(i%hill::profiles);
                v[i]={x,1.-x,2.*x};
            }
            for(int i=0;i<int(a.size());i++) {
                auto& z=a[i];
                z.x=(i%hill::samples)*9./hill::samples;
                z.p=base+2*j+i/hill::samples+.001*(i%hill::samples);
                z.cf=z.p*3.;
                z.ctop=-z.p;
                for(int k=0;k<4;k++) z.rates[k]=z.p+k;
            }
            input.upload(v);
            data.upload(a);
            hill::Drive d{base+2*j,.875};
            gpu::check(cudaMemcpy(force.data(),&d,sizeof(d),cudaMemcpyHostToDevice),"drive");
            hill::profilesMean<<<blocks(hill::profiles),threads>>>(n,input.data(),j+1,station.data());
            hill::wallMean<<<blocks(hill::samples),threads>>>(n,data.data(),j+1,wall.data(),force.data(),avg.data());
        }
        hill::normalize<<<blocks(hill::profiles),threads>>>(count,n,station.data(),wall.data(),avg.data());
        gpu::check(cudaGetLastError(),"window reduction");
        auto controller=avg.download()[0];
        closeTo(controller.increment,base+count-1,1.e-14,"mean controller");
        closeTo(controller.unitRate,.875,0.,"static unit rate");
        auto rows=wall.download();
        auto moments=station.download();
        for(int i=0;i<hill::profiles;i++) {
            double mean=base+count-1+2.+.001*i;
            // The two variances add. Squaring the means loses both.
            double sq=mean*mean+2.+(count*count-1)/3.;
            auto p=moments[i];
            closeTo(p.u,mean,1.e-13,"mean streamwise velocity");
            closeTo(p.v,1.-mean,1.e-13,"mean vertical velocity");
            closeTo(p.w,2.*mean,1.e-13,"mean spanwise velocity");
            closeTo(p.uu,sq,1.e-12,"streamwise second moment");
            closeTo(p.vv,1.-2.*mean+sq,1.e-12,"vertical second moment");
            closeTo(p.ww,4.*sq,1.e-12,"spanwise second moment");
            closeTo(p.uv,mean-sq,1.e-12,"mixed second moment");
            if(i>=hill::samples)continue;
            auto r=rows[i];
            closeTo(r.x,i*9./hill::samples,1.e-14,"wall station");
            closeTo(r.p,mean,1.e-13,"wall pressure");
            closeTo(r.cf,3.*mean,1.e-13,"lower wall stress");
            closeTo(r.ctop,-mean,1.e-13,"upper wall stress");
            for(int j=0;j<4;j++)closeTo(r.rates[j],mean+j,1.e-13,"offset wall samples");
        }
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
