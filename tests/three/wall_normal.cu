#include "three/wall_normal.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>

using namespace arborflow::three;
using arborflow::Dual;
namespace {
// A rigidly rotated reference line with a nonzero surface dilation.
// The derivative acts on the orientation and on the material coordinate.
__device__ Tangent exact(Tangent n,Tangent t,Dual r) {
    return Tangent{.2,-.4,.1}+t*(r+.25*r*r)+cross(n,t)*(.3*r*r)
           +n*(-.07*r+.3*r*r+.17*r*r*r);
}

__global__ void verify(double* errors) {
    int id=threadIdx.x;
    WallNormalLine line{2*(id%2)};
    Dual angle{2.*pi*(id/2)/32.,1.};
    double tilt=pi*((id/2)%7-3)/7.;
    Dual x=arborflow::cosine(angle),y=arborflow::sine(angle);
    Tangent n{x*cos(tilt),y*cos(tilt),sin(tilt)},t{-y,x,0.};
    Tangent grad[3],u[3];
    for(int i=0;i<3;i++) {
        // The off-surface extension is arbitrary in the normal direction.
        grad[i]=t*(.2*t[i])+n*(4.*n[i]);
        u[i]=exact(n,t,.5*(i-line.end));
    }
    Dual slope=.35*line.normalStrain(n,grad);
    Dual s{.1+.8*(id%13)/12.,.15};
    auto diff=line.evaluate(u,n,s,slope)-exact(n,t,s-.5*line.end);
    int k=15*id;
    for(int j=0;j<3;j++) {
        errors[k++]=diff[j].v;
        errors[k++]=diff[j].d;
    }
    errors[k++]=slope.v+.07;
    errors[k++]=slope.d;

    // Independent constant/linear pressure tests and discrete work.
    double v[]={.9,x.v,-.2},m[]={y.v,.37,-.7},tau[]={.05,-.6,x.v};
    double q0=0.,q1=0.,balance=0.,work=0.;
    for(int i=0;i<3;i++) {
        double dv=0.,r=.5*(i-line.end);
        Dual gradV=slope*line.bubbleSlope(i);
        for(int j=0;j<3;j++) {
            dv+=(line.derivative(i,j)-deriv(i,j))*v[j];
            gradV=gradV+dot(n,u[j])*line.derivative(i,j);
        }
        errors[k++]=gradV.v-(-.07+.6*r+.51*r*r);
        double a=line.rateCorrection(i,v,m,tau);
        q0+=weight(i)*dv;
        q1+=weight(i)*(i-1)*dv;
        balance+=weight(i)*a;
        work+=weight(i)*(v[i]*a+dv*tau[i]);
    }
    errors[k++]=q0;
    errors[k++]=q1;
    errors[k++]=balance;
    errors[k]=work;
}
}

int main() {
    gpu::DeviceArray<double> errors(64*15);
    verify<<<1,64>>>(errors.data());
    gpu::check(cudaGetLastError(),"affine wall basis");
    double peak=0;
    for(double x:errors.download()) {
        closeTo(x,0.,1.e-12,"rotated wall identity");
        peak=std::max(peak,std::abs(x));
    }
    std::cout<<std::setprecision(10)<<"lines=64 max_defect="<<peak<<'\n';
}
