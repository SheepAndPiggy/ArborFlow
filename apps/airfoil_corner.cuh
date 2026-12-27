#pragma once
#include "airfoil_geometry.cuh"
#include "three/pressure_trace.cuh"
#include "three/sample.cuh"
#include <math_constants.h>

namespace aero::corner {
// Local Stokes expansion in the exterior wedge of this particular
// closed NACA 0012. Angles are measured from the positive x axis.
constexpr int angles=96,ringCount=4,points=angles*ringCount,modes=6,columns=modes+1;
constexpr int usedSites=296;
constexpr double alpha=3.000656386004911;
struct Mode {
    double mu;
    bool odd;
};
// Six non-degenerate exponents between 0 and 2. mu=1 is a
// spurious root of the odd characteristic determinant.
__host__ __device__ inline Mode mode(int k) {
    constexpr Mode roots[]={{.5002238996106942,false},{.5490312480627355,true},
                            {1.0987211168961264,false},{1.4987968362244266,false},
                            {1.6498999615512269,true},{1.9958659356163377,true}};
    return roots[k];
}
// f is even (cosine) or odd (sine) and f''(alpha)=1. Velocity
// components in the polar basis. The third component is the pressure
// times the fitting radius divided by the kinematic viscosity.
__host__ __device__ inline Point basis(Mode m,double ratio,double theta) {
    double l=m.mu-1.,r=m.mu+1.;
    auto v=[&](double a){ return m.odd ? sin(a) : cos(a); };
    auto w=[&](double a){ return m.odd ? cos(a) : -sin(a); };
    double a=v(l*alpha),b=v(r*alpha);
    double u=v(l*theta)/a-v(r*theta)/b;
    double d=l*w(l*theta)/a-r*w(r*theta)/b;
    double y=pow(ratio,m.mu);
    return {d*y/(4*m.mu),-r*u*y/(4*m.mu),y*w(l*theta)/(ratio*a)};
}
struct Site {
    Point position;
    Point phi[modes];
    double cosine,sine;
    bool used;
};
struct Fit {
    double weights[columns];
    double residual;
    int count;
};
__global__ void setup(Site* sites,double h,double center) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=points)return;
    constexpr double radii[]={2.,2.25,2.5,3.};
    double r=radii[i/angles],theta=alpha*(2.*(i%angles+.5)/angles-1.);
    auto& p=sites[i];
    p.used=alpha-fabs(theta)>=asin(1.5/r);
    if(!p.used)return;
    sincos(theta,&p.sine,&p.cosine);
    p.position={nose+chord+r*h*p.cosine,center+r*h*p.sine,0.};
    for(int j=0;j<modes;j++)p.phi[j]=basis(mode(j),r*.5,theta);
}
__global__ void collect(TraceData<double> data,const Site* sites,const Point* projected,
                        double scale,Point* sample) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/8;
    if(i>=points || !sites[i].used) return;
    const auto& q=sites[i];
    bool valid=true;
    auto u=interpolate<double,true>(data.grid,data.resolution,projected,q.position,data.support,valid);
    double p=interpolate<double,true>(data.grid,data.resolution,data.pressure,q.position,data.support,valid);
    if(threadIdx.x%8==0)
        sample[i]={q.cosine*u.x+q.sine*u.y,q.cosine*u.y-q.sine*u.x,
                   valid ? (p-*data.reference)/scale : CUDART_NAN};
}
// One small least squares problem at each observation time. All
// components are scaled before forming the Gram matrix. The last
// column is a constant pressure, independent of the flow gauge.
__global__ void solve(const Site* sites,const Point* sample,Fit* result) {
    constexpr int width=columns+1;
    __shared__ double gram[columns][width];
    // Subtract an actual sample before the reduction so that a
    // quiescent state with arbitrary pressure is recovered exactly.
    double gauge=sample[angles/2].z;
    int k=threadIdx.x;
    if(k<columns*width) {
        int a=k/width,b=k%width;
        double sum=0.;
        for(int j=0;j<points;j++) {
            auto& s=sites[j];
            if(!s.used)continue;
            Point left=a==modes ? Point{0.,0.,1.} : s.phi[a];
            Point right=b==columns ? sample[j] : b==modes ? Point{0.,0.,1.} : s.phi[b];
            if(b==columns) right.z-=gauge;
            sum+=dot(left,right);
        }
        gram[a][b]=sum;
    }
    __syncthreads();
    if(k)return;
    Fit f{};
    f.count=int(gram[modes][modes]);
    double mean=gram[modes][columns]/f.count;
    for(int i=0;i<columns;i++) {
        for(int j=0;j<=i;j++) {
            double s=gram[i][j];
            for(int l=0;l<j;l++)s-=gram[i][l]*gram[j][l];
            if(j==i && !(s>1.e-12)) { f.residual=CUDART_NAN; *result=f; return; }
            gram[i][j]=j==i ? sqrt(s) : s/gram[j][j];
        }
        double b=gram[i][columns];
        for(int j=0;j<i;j++)b-=gram[i][j]*f.weights[j];
        f.weights[i]=b/gram[i][i];
    }
    for(int i=modes;i>=0;i--) {
        double b=f.weights[i];
        for(int j=i+1;j<columns;j++)b-=gram[j][i]*f.weights[j];
        f.weights[i]=b/gram[i][i];
    }
    double norm=0.,err=0.;
    for(int i=0;i<points;i++) if(sites[i].used) {
        auto b=sample[i];
        b.z-=gauge;
        auto r=b-Point{0.,0.,f.weights[modes]};
        for(int j=0;j<modes;j++)r=r-sites[i].phi[j]*f.weights[j];
        b.z-=mean;
        err+=dot(r,r);
        norm+=dot(b,b);
    }
    f.weights[modes]+=gauge;
    f.residual=norm>0. ? sqrt(err/norm) : err==0. ? 0. : CUDART_NAN;
    *result=f;
}
// At the upper wall the tangent and the solid-to-fluid normal are -er
// and -e_theta. Their signs determine the lower-wall shear.
__device__ inline double2 atWall(const Fit& f,double side,double ratio,double scale) {
    double cp=f.weights[modes],cf=0.;
    for(int k=0;k<modes;k++) {
        auto m=mode(k);
        double a=(m.mu-1.)*alpha;
        double b=f.weights[k]*pow(ratio,m.mu-1.)*(m.odd ? 1. : side);
        cf+=b;
        cp+=b*(m.odd ? 1./tan(a) : -tan(a));
    }
    return {2*scale*cp,2*scale*cf};
}
} // namespace aero::corner
