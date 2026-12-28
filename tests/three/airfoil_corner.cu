#include "airfoil_corner.cuh"
#include "check.hpp"
#include <iomanip>
#include <limits>

using namespace arborflow::three;
using namespace aero::corner;

namespace {
constexpr double dx=.002;
Point difference(Mode m,double a,bool second=false) {
    constexpr int weights[2][5]={{1,-8,0,8,-1},{-1,16,-30,16,-1}};
    Point out{};
    for(int j=-2;j<=2;j++) {
        Point v=basis(m,1.,a+dx*j);
        for(int i=0;i<3;i++)out[i]+=weights[second][j+2]*v[i];
    }
    for(int i=0;i<3;i++)out[i]/=second ? 12*dx*dx : 12*dx;
    return out;
}
// Check both components of -grad p + Laplacian u = 0 and div u = 0
// at unit radius. Differentiate with respect to angle independently.
void equations() {
    closeTo(alpha,pi+std::atan(.5*aero::curve(1.).d),5.e-16,"section angle");
    double worst=0.;
    for(int k=0;k<modes;k++) {
        auto m=mode(k);
        double mu=m.mu;
        require(mu>0. && mu<2. && mu!=1. && (!k || mu>mode(k-1).mu),"exponent order");
        closeTo(sin(2*alpha*mu),(m.odd?1.:-1.)*mu*sin(2*alpha),4.e-15,"characteristic root");
        for(int j=-16;j<=16;j++) {
            double a=alpha*j/16.;
            Point u=basis(m,1.,a),d=difference(m,a),q=difference(m,a,true);
            double div=(mu+1)*u.x+d.y;
            double x=(mu*mu-1.)*u.x+q.x-2*d.y-(mu-1.)*u.z;
            double y=(mu*mu-1.)*u.y+q.y+2*d.x-d.z;
            auto error=std::sqrt(x*x+y*y+div*div);
            require(error<2.e-7,"Stokes equations");
            worst=std::max(error,worst);
            if(abs(j)==16) {
                closeTo(u.x,0.,1.e-12,"radial no slip");
                closeTo(u.y,0.,1.e-12,"angular no slip");
                closeTo(d.x,j>0 || !m.odd ? 1. : -1.,1.e-8,"normalized stress");
            }
        }
    }
    std::cout<<"max_equation_error="<<worst<<'\n';
}
__global__ void walls(const Fit* input,double2* stress) {
    int k=threadIdx.x;
    stress[k]=atWall(*input,k ? -1. : 1.,.17,.25);
}

void fit() {
    gpu::DeviceArray<Site> sites(points);
    gpu::DeviceArray<Point> input(points);
    gpu::DeviceArray<Fit> result(1);
    gpu::DeviceArray<double2> stress(2);
    // The host oracle downloads the entire array, including the
    // unused samples and alignment padding skipped by the kernel.
    sites.fillBytes(0);
    setup<<<blocks(points),threads>>>(sites.data(),1./512,.5);
    auto ring=sites.download();
    for(double gauge:{0.,13.5,-37.}) {
        // Independent angle from coordinates and an arbitrary mix of
        // singular and regular modes. Include a constant pressure case.
        std::vector<Point> data(points);
        double a[]={.014,-.012,.038,.056,-.033,.004};
        if(gauge<0) for(auto& x:a)x=0.;
        for(int i=0;i<points;i++) if(ring[i].used) {
            auto v=ring[i].position;
            double x=v.x-aero::nose-aero::chord,y=v.y-.5;
            auto& b=data[i];
            b.z=gauge;
            for(int j=0;j<modes;j++) {
                Point v=basis(mode(j),hypot(x,y)*256.,atan2(y,x));
                for(int k=0;k<3;k++)b[k]+=v[k]*a[j];
            }
        }
        input.upload(data);
        solve<<<1,64>>>(sites.data(),input.data(),result.data());
        walls<<<1,2>>>(result.data(),stress.data());
        Fit f=result.download()[0];
        std::cout<<"samples="<<f.count<<" residual="<<f.residual<<'\n';
        require(f.count==usedSites && f.residual<1.e-12,"local fit");
        for(int j=0;j<modes;j++)closeTo(f.weights[j],a[j],1.e-12,"coefficient");
        closeTo(f.weights[modes],gauge,1.e-12,"pressure gauge");
        auto out=stress.download();
        for(int side:{1,-1}) {
            double p=gauge,t=0.;
            for(int j=0;j<modes;j++) {
                auto m=mode(j);
                p+=a[j]*basis(m,.17,side*alpha).z;
                t+=a[j]*side*pow(.17,m.mu-1.)*difference(m,side*alpha).x;
            }
            auto q=out[side<0];
            closeTo(q.x,.5*p,2.e-12,"two-sided pressure");
            closeTo(q.y,.5*t,1.e-9,"oriented shear");
        }
    }
    std::vector<Point> invalid(points);
    invalid[angles/2+2].z=std::numeric_limits<double>::quiet_NaN();
    input.upload(invalid);
    solve<<<1,64>>>(sites.data(),input.data(),result.data());
    require(!std::isfinite(result.download()[0].residual),"reject missing sample");
}
}
int main() try {
    std::cout<<std::setprecision(12);
    equations();
    fit();
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
