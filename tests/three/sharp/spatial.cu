#include "fixture.cuh"
#include "three/sharp/advance.cuh"
#include "check.hpp"
#include <chrono>
#include <iomanip>
#include <string_view>

using namespace sharp_test;
namespace {
constexpr double low=.3583,high=1.092,nu=.0008;
constexpr Point normal{2./7,3./7,6./7};

// Divergence-free by construction: the x,z circulation is the curl of
// a stream function proportional to [(z-lo)(hi-z)]^2 sin(kx).
struct Wave {
    static constexpr double k=3.7,l=2.9,m=1.9,b=.35,c=.9;
    double velocityScale=1.,pressureScale=1.;
    __device__ double amplitude(double t) const {return velocityScale*(1.+.3*sin(11.*t));}
    __device__ Sample<double> exact(Point x,Point* lap=nullptr) const {
        double h=(x.z-low)*(high-x.z),d=low+high-2.*x.z;
        double r=h*h,s=2.*h*d,q=2.*d*d-4.*h;
        double sx=sin(k*x.x),cx=cos(k*x.x),sy=sin(l*x.y),cy=cos(l*x.y);
        double a=.15+.3*sy;
        if(lap)*lap={-2.*a-.3*l*l*sy*h+c*(-12.*d-k*k*s)*sx,
                     b*cx*(-2.-k*k*h),-c*k*(q-k*k*r)*cx};
        Sample<double> v{};
        v.u={a*h+c*s*sx,b*h*cx,-c*k*r*cx};
        v.grad.col[0]={c*k*s*cx,-b*k*h*sx,c*k*k*r*sx};
        v.grad.col[1]={.3*l*cy*h,0.,0.};
        v.grad.col[2]={a*d+c*q*sx,b*d*cx,-c*k*s*cx};
        return v;
    }
    __device__ double pressure(Point x,Point& gradient) const {
        double X=k*x.x+.1,Y=l*x.y+.3,Z=m*x.z+.4;
        gradient={.12*k*cos(X)*cos(Y)*cos(Z),-.12*l*sin(X)*sin(Y)*cos(Z),
                  -.12*m*sin(X)*cos(Y)*sin(Z)};
        return .12*sin(X)*cos(Y)*cos(Z);
    }
    __device__ Point velocity(Point x,double t) const {return exact(x).u*amplitude(t);}
    __device__ Point rate(Point x,double t) const {return exact(x).u*(velocityScale*3.3*cos(11.*t));}
    __device__ Point force(Point x,double t) const {
        Point lap,g;
        auto s=exact(x,&lap);
        pressure(x,g);
        double a=amplitude(t);
        auto f=rate(x,t)+g*pressureScale-lap*(nu*a);
        for(int i=0;i<3;i++)f=f+s.grad.col[i]*(a*a*s.u[i]);
        return f;
    }
};

enum Metric {
    volume,area,u2,ue,v2,ve,div2,exactGradient2,p1,p2,pe1,pe2,pw2,pw1,pwe1,pwe2,
    grad2,gradError,wall2,wallError,wallSlip,reverse,wrongSign,metrics
};

__device__ double square(double x) {return x*x;}

// Independent five-point rule (distinct from residual quadrature).
__global__ void assess(Coupling<double> op,const Field<double>* field,const double* p,
                       double t,Wave wave,double* result) {
    auto s=op.space;
    int id=blockIdx.x,tid=threadIdx.x;
    bool right=id%2;
    auto& f=s.domain.mesh.faces[id/2];
    int piece=right ? f.right:f.left;
    if(piece<0 || tid>=25)return;
    auto centre=s.domain.mesh.cells[piece].centre;
    int group=s.domain.group[piece];
    auto& a=s.mass[group];
    auto d=directions(a.chart,*s.frame);
    auto pressure=p+np*group;
    auto extra=curvature(op,group,p);
    auto pivot=a.chart.local(s.domain.groups[group].centre);
    bool wall=f.boundary==Boundary::Lower || f.boundary==Boundary::Upper;
    constexpr double x[]={.046910077030668,.23076534494715845,.5,.7692346550528415,.953089922969332};
    constexpr double w[]={.11846344252809454,.23931433524968323,.28444444444444444,.23931433524968323,.11846344252809454};
    int i=tid%5,j=tid/5;
    auto v=f.vertex(0,right);
    double height=dot(v-centre,f.normal)*(right ? -1.:1.);
    double data[metrics]{};
    // Fixed denominators also for the pure gradient and zero-pressure controls.
    double amp=Wave{}.amplitude(t);
    for(int k=2;k<f.polygon.count;k++) {
        auto e=f.vertex(k-1,right)-v,b=f.vertex(k,right)-v;
        auto point=v+e*x[i]+b*((1.-x[i])*x[j]);
        double areaWeight=dot(f.normal,cross(e,b))*(1.-x[i])*w[i]*w[j];
        #pragma unroll 1
        for(int r=0;r<5+int(wall);r++) {
            auto z=r==5 ? point:centre+(point-centre)*x[r];
            auto y=a.chart.local(z),location=s.frame->project(z);
            auto sol=evaluate(field[group],y,d,a.cubic);
            auto ref=wave.exact(location);
            Point grad;
            double exact=wave.pressure(location,grad);
            double error=pressureValue(pressure,y,extra,pivot)-exact*wave.pressureScale;
            if(r==5) {
                auto shear=strain(sol.grad).column(2)*2.;
                auto want=strain(ref.grad).column(2)*(2.*amp);
                shear.z=want.z=0.;
                auto diff=shear-want*wave.velocityScale;
                data[area]+=areaWeight;
                data[pw1]+=areaWeight*exact;
                data[pw2]+=areaWeight*square(exact);
                data[pwe1]+=areaWeight*error;
                data[pwe2]+=areaWeight*square(error);
                data[grad2]+=areaWeight*square(grad.z);
                data[gradError]+=areaWeight*square(pressureGradient(pressure,y,d,extra,pivot).z-grad.z*wave.pressureScale);
                data[wall2]+=areaWeight*dot(want,want);
                data[wallError]+=areaWeight*dot(diff,diff);
                data[wallSlip]+=areaWeight*dot(sol.u,sol.u);
                data[wrongSign]+=areaWeight*(shear.x*want.x*wave.velocityScale<0.);
                data[reverse]+=areaWeight*(want.x*(f.boundary==Boundary::Lower ? 1.:-1.)<0.);
            } else {
                double W=areaWeight*height*w[r]*x[r]*x[r];
                auto velocity=ref.u*amp;
                auto diff=sol.u-velocity*wave.velocityScale;
                data[volume]+=W;
                data[u2]+=W*dot(velocity,velocity);
                data[ue]+=W*dot(diff,diff);
                data[v2]+=W*square(velocity.z);
                data[ve]+=W*square(diff.z);
                double div=0.;
                for(int l=0;l<3;l++) {
                    div+=sol.grad.col[l][l];
                    data[exactGradient2]+=W*dot(ref.grad.col[l],ref.grad.col[l])*amp*amp;
                }
                data[div2]+=W*div*div;
                data[p1]+=W*exact;
                data[p2]+=W*square(exact);
                data[pe1]+=W*error;
                data[pe2]+=W*square(error);
            }
        }
    }
    for(int k=0;k<metrics;k++)atomicAdd(result+k,data[k]);
}

struct Error {double u,v,p,div,wall,pWall,dp,sign;};

// Sum local absolute differences so that a cancellation between the two
// walls, or between adjacent groups, cannot hide traction errors.
void checkReaction(Space<double> s,const Loads<double>& load,const std::vector<double>& r) {
    auto b=copy(load.cells(),s.domain.count);
    auto g=copy(s.domain.groups,s.domain.count);
    double free=0.,normal=0.,shear=0.;
    for(int i=0;i<s.domain.count;i++) {
        Point d{};
        for(int j=0;j<3;j++) {
            auto& a=b[i];
            d[j]=a.body[j]-a.rate[j]-a.openFlux[j]-a.wall[j];
            if(!g[i].wall)free=std::max(free,std::abs(d[j]));
        }
        if(g[i].wall) {
            shear+=std::hypot(d.x,d.y);
            normal+=std::abs(d.z);
        }
    }
    shear/=nu*std::sqrt(r[area]*r[wall2]);
    normal/=std::sqrt(r[area]*r[pw2]-r[pw1]*r[pw1]);
    std::cout<<" free="<<free<<" shear_gap="<<shear<<" pressure_gap="<<normal;
    require(free<1.e-10 && std::isfinite(shear+normal),"local momentum budget");
}

Error solve(int roots,bool cubic,int steps,double end,bool scaled,bool quadratic,Wave wave={}) {
    auto cuts=scaled ? std::vector<double>{low,low+.18/roots,low+.5/roots,high-.5/roots,high-.18/roots,high}
                     : std::vector<double>{low,.427,.533,.877,1.007,high};
    Fixture<double> grid(roots,normal,cuts,cubic,octree::PeriodicAxes::None,quadratic);
    auto s=grid.space;
    auto& m=s.domain;
    Advance<double> solver(grid.op,{nu,0.});
    solver.initialize(wave,0.);
    gpu::check(cudaDeviceSynchronize(),"start MMS");
    auto start=std::chrono::steady_clock::now();
    double dt=steps ? end/steps : 0.;
    for(int j=0;j<steps;j++)solver.step(wave,j*dt,dt);
    gpu::check(cudaDeviceSynchronize(),"end MMS");
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    Loads<double> load;
    auto p=solver.pressure(wave,end,&load);
    gpu::DeviceArray<Field<double>> field(m.count);
    reconstruct(s,solver.velocity(),field.data());
    gpu::DeviceArray<double> result(metrics);
    result.fillBytes(0);
    assess<<<m.mesh.faceCount*2,32>>>(grid.op,field.data(),p,end,wave,result.data());
    auto r=result.download();
    auto variance=[&](int i,int j,int a){return r[j]-r[i]*r[i]/r[a];};
    double gauge=r[pe1]/r[volume];
    Error e{sqrt(r[ue]/r[u2]),sqrt(r[ve]/r[v2]),sqrt(variance(pe1,pe2,volume)/variance(p1,p2,volume)),
            sqrt(r[div2]/r[exactGradient2]),sqrt(r[wallError]/r[wall2]),
            sqrt((r[pwe2]-2.*gauge*r[pwe1]+gauge*gauge*r[area])/variance(pw1,pw2,area)),
            sqrt(r[gradError]/r[grad2]),r[wrongSign]/r[area]};
    std::cout<<"roots="<<roots<<" cubic="<<cubic<<" scaled="<<scaled<<" groups="<<m.count<<" steps="<<steps<<" t="<<end
             <<" flow="<<wave.velocityScale<<" grad="<<wave.pressureScale<<" recovery="<<quadratic
             <<" u="<<e.u<<" v="<<e.v<<" p="<<e.p<<" div="<<e.div<<" shear="<<e.wall
             <<" wall_p="<<e.pWall<<" dpdn="<<e.dp<<" reverse="<<r[reverse]/r[area]
             <<" wrong_sign="<<e.sign<<" slip="<<sqrt(r[wallSlip]/r[area])
             <<" it="<<solver.stats().steps<<" ms_step="<<(steps?ms/steps:0.);
    checkReaction(s,load,r);
    std::cout<<'\n';
    require(r[wallSlip]<1.e-20 && r[reverse]>.01*r[area] && std::isfinite(e.u+e.v+e.p+e.wall+e.pWall+e.dp),
            "nonfinite error, wall slip or no sign change");
    return e;
}
}

int main(int argc,char** argv) {
    std::cout<<std::unitbuf<<std::setprecision(8);
    bool recovery=argc>1 && std::string_view(argv[argc-1])=="recover";
    if(recovery)--argc;
    if(argc==2 && std::string_view(argv[1])=="isolate") {
        for(bool cubic:{false,true})for(Wave wave: {Wave{1.,0.},Wave{0.,1.}}) {
            auto e=solve(8,cubic,200,.04,true,recovery,wave);
            double limit=wave.pressureScale==0. ? .002 : recovery ? .016:.045;
            require(e.u<(recovery?.002:.006) && e.wall<limit,"gradient control regression");
        }
        return 0;
    }
    if(argc==2 && std::string_view(argv[1])=="duration") {
        for(bool cubic:{false,true}) {
            auto a=solve(8,cubic,200,.04,true,recovery);
            auto b=solve(8,cubic,400,.04,true,recovery);
            std::cout<<"dt_changes u="<<a.u-b.u<<" p="<<a.p-b.p<<" shear="<<a.wall-b.wall
                     <<" wall_p="<<a.pWall-b.pWall<<" dpdn="<<a.dp-b.dp<<'\n';
            require(std::abs(a.u-b.u)+std::abs(a.p-b.p)+std::abs(a.wall-b.wall)
                    +std::abs(a.pWall-b.pWall)+std::abs(a.dp-b.dp)<1.e-6,"temporal change in spatial errors");
            if(recovery)require(b.pWall<.0025 && b.dp<.03 && b.wall<.016,"extended pressure and shear");
        }
        return 0;
    }
    bool converged=true;
    for(bool cubic:{false,true}) {
        for(bool scaled:{false,true}) {
            Error prev{};
            for(int n=2;n<=(argc>1?16:4);n*=2) {
                auto e=solve(n,cubic,argc>1 ? 16:4,.0004,scaled,recovery);
                if(n>2 && !(e.u<prev.u*.5 && e.v<prev.v*.5 && e.p<prev.p*.5 && e.div<prev.div*.6
                         && e.wall<prev.wall && e.pWall<prev.pWall*.5 && e.dp<prev.dp*.8)) {
                    converged=false;
                    std::cout<<"refinement check failed: shear="<<e.wall/prev.wall
                             <<" wall_p="<<e.pWall/prev.pWall<<" dpdn="<<e.dp/prev.dp<<'\n';
                }
                if(n==4)require(e.wall<.01 && e.pWall<.065 && e.sign<.002,"coarse wall error");
                if(n==16)require(e.wall<.004 && e.pWall<.0045 && e.sign<.0002,"fine wall error");
                prev=e;
            }
        }
    }
    require(converged,"oblique spatial convergence");
}
