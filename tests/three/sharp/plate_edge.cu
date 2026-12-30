#include "plate_fixture.cuh"
#include "three/sharp/tip_advance.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <optional>
#include <string_view>

using namespace sharp_test;
namespace {
constexpr double visc=.002,strength=.05,radius=.205,tip=.75;
struct Exact {
    Point u,f;
    double pressure;
};

// A 2*pi slit ends at the right tip. The two biharmonic modes
// generate independent singular pressure and wall shear. The compact
// radial factor keeps the mode away from all other boundaries.
struct Slit {
    bool alternate=false;
    __device__ Exact sample(Point p) const {
        double x=p.x-tip,y=p.z-.5,r=sqrt(x*x+y*y);
        double R=alternate?.18:radius,odd=alternate?-.7:1.;
        if(!(r>0. && r<R))return {};
        double theta=atan2(y,x),c=x/r,s=y/r,t=sqrt(r);
        double a=cos(.5*theta),b=sin(.5*theta),u=cos(1.5*theta),v=sin(1.5*theta);
        double f=u+3.*a+odd*(v+b);
        double fp=-1.5*(v+b)+odd*(1.5*u+.5*a);
        double fpp=-2.25*u-.75*a-odd*(2.25*v+.25*b);
        double g=6.*a+2.*odd*b,P=6.*b-2.*odd*a;
        double q=r/R,z=1.-q*q;
        double h=z*z*z*z,d=-8.*q*z*z*z/R;
        double dd=(48.*q*q*z*z-8.*z*z*z)/(R*R);
        double d3=(144.*q*z*z-192.*q*q*q*z)/(R*R*R);
        if(alternate) {
            d3=d3*z-6.*q*dd/R-6.*d/(R*R);
            dd=dd*z-4.*q*d/R-2.*h/(R*R);
            d=d*z-2.*q*h/R;
            h*=z;
        }
        double A=1.5*h+r*d;
        double vr=t*h*fp,vt=-t*A*f;
        // Polar advection, including differentiation of the unit vectors.
        double fr=(vr*(.5*h+r*d)*fp+vt*(h*fpp+A*f))/t;
        double ft=(-vr*(.75*h+3.*r*d+r*r*dd)*f+vt*(h-A)*fp)/t;
        // Combine the singular parts of grad p and -nu Laplacian u
        // analytically before evaluating the forcing.
        double w=4.*d+r*dd,dw=2.*d+5.5*r*dd+r*r*d3;
        fr=strength*(strength*fr+visc*(d*P-w*fp)/t);
        ft=strength*(strength*ft+visc*(d*g+dw*f)/t);
        return {{strength*(c*vr-s*vt),0.,strength*(s*vr+c*vt)},
                {c*fr-s*ft,0.,s*fr+c*ft},strength*visc*P*h/t};
    }
    __device__ Point velocity(Point x,double) const {return sample(x).u;}
    __device__ Point force(Point x,double) const {return sample(x).f;}
    __device__ Point rate(Point,double) const {return {};}
};

__global__ void checkSource(double* errors,Slit data) {
    int i=threadIdx.x;
    double r=.012+.18*(i+.5)/threads,angle=2.9*sin(1.23*i);
    Point x{tip+r*cos(angle),0.,.5+r*sin(angle)};
    auto a=data.sample(x);
    double div=0.;
    Point result{};
    constexpr double h=1.e-5;
    for(int k=0;k<3;k+=2) {
        Point d{};d[k]=h;
        auto b=data.sample(x+d),c=data.sample(x-d),v=data.sample(x+d*2.),w=data.sample(x-d*2.);
        auto du=((b.u-c.u)*8.-(v.u-w.u))*(1./(12.*h));
        auto lap=((b.u+c.u)*16.-a.u*30.-(v.u+w.u))*(1./(12.*h*h));
        result=result+du*a.u[k]-lap*visc;
        result[k]+=(8.*(b.pressure-c.pressure)-(v.pressure-w.pressure))/(12.*h);
        div+=du[k];
    }
    errors[i]=sqrt(dot(result-a.f,result-a.f)+div*div);
}

// Integral of r^(-1/2) (1-r^2/R^2)^4 from zero. The pressure
// gradient has no finite integral at the tip, so exclude it there.
double tractionIntegral(double r,bool alternate) {
    double R=alternate?.18:radius;
    r=std::clamp(r,0.,R);
    double t=r*r/(R*R);
    if(alternate)return 2.*sqrt(r)*(1.+t*(-1.+t*(10./9.+t*(-10./13.+t*(5./17.-t/21.)))));
    return 2.*sqrt(r)*(1.+t*(-4./5.+t*(6./9.+t*(-4./13.+t/17.))));
}

struct Defects {
    double jump,shear,totalJump,totalShear;
};
// Resolve a fixed disk in all controls, even when the tip space is off.
__global__ void mark(octree::OcTreeDeviceView tree,int level,std::uint8_t* flags) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=tree.count)return;
    auto b=octree::cellBox(tree.grid,tree.codes[i],tree.levels[i]);
    double x=fmax(0.,fmax(tip-b.hi[0],b.lo[0]-tip));
    double y=fmax(0.,fmax(.5-b.hi[1],b.lo[1]-.5));
    flags[i]=tree.levels[i]<level && x*x+y*y<.24*.24;
}

Defects run(int n,int levels,int steps,double dt,bool recovery,double support=0.,int disk=0,
            bool alternate=false,bool predict=true) {
    PlateGrid<double> g(n,2,0.,0.,.5,levels,.26/n);
    if(disk) {
        for(int j=0;j<disk;j++) {
            auto tree=g.tree.deviceView();
            gpu::DeviceArray<std::uint8_t> flags(tree.count);
            mark<<<blocks(tree.count),threads>>>(tree,disk+octree::kBaseLevel,flags.data());
            if(!g.tree.splitLeaves(flags.data()))break;
            g.tree.balance();
        }
        auto tree=g.tree.deviceView();
        g.fluid=g.geometry.build(tree,g.patches.build(tree),g.layers,g.plate);
    }
    Aggregates<double> ag;
    auto part=ag.build(g.tree.deviceView(),g.layers,g.fluid,.25);
    ModalSpace<double> modal;
    auto s=modal.build(part,g.layers,g.plate.tangent,0,true);
    arborflow::three::sharp::Gradient<double> matrix;
    auto op=matrix.build(s,recovery);
    Slit data{alternate};
    std::optional<Advance<double>> base;
    std::optional<TipAdvance<double>> enriched;
    if(support>0.) {
        enriched.emplace(op,g.tree.deviceView().grid,Tip<double>{tip,.5,support,1},visc);
        if(predict)enriched->enablePressurePrediction();
        enriched->initialize(data);
    } else {
        base.emplace(op,Transport<double>{visc,0.});
        if(predict)base->enablePressurePrediction();
        base->initialize(data,0.);
    }
    auto faces=copy(g.fluid.faces,g.fluid.faceCount);
    Loads<double> loads;
    double measured=0.;
    int iterations=0;
    Defects answer{};
    for(int j=0;j<2;j++) {
        using Clock=std::chrono::steady_clock;
        if(j) {
            auto begin=Clock::now();
            for(int i=0;i<steps;i++) {
                if(enriched)enriched->step(data,dt);
                else base->step(data,i*dt,dt);
                iterations+=enriched?enriched->stageIterations():base->stageIterations();
            }
            gpu::check(cudaDeviceSynchronize(),"time tip steps");
            measured=std::chrono::duration<double,std::milli>(Clock::now()-begin).count()/steps;
        }
        std::vector<Point> v;
        if(enriched) {
            v=copy(enriched->wall(data),g.fluid.faceCount);
            auto a=copy(enriched->strength(),1).front(),b=copy(enriched->pressureStrength(),1).front();
            std::cout<<"alpha="<<a[0]<<","<<a[1]<<" beta/nu="<<b[0]/visc<<","<<b[1]/visc<<" ";
        } else {
            base->pressure(data,j*steps*dt,&loads);
            for(auto f:copy(loads.faces(),g.fluid.faceCount))v.push_back({f.pressure,f.shear.x,f.shear.y});
        }
        double odd=alternate?-.7:1.;
        double p=0.,tau=0.,pa=0.,ta=0.,sumP=0.,sumT=0.,area=0.;
        int pairs=0;
        for(int i=0;i<g.fluid.faceCount;i++) {
            auto& f=faces[i];
            if(f.left<0 || (f.boundary!=Boundary::Lower && f.boundary!=Boundary::Upper))continue;
            int upper=f.boundary==Boundary::Lower?i:i+1,lower=2*i+1-upper;
            double a=1.,b=-1.;
            for(int k=0;k<f.polygon.count;k++) {
                double r=tip-f.polygon.point[k].x;
                a=std::min(a,r);b=std::max(b,r);
            }
            require(b>a && a>=-1.e-13,"invalid tip face");
            double m=strength*visc*(tractionIntegral(b,alternate)-tractionIntegral(a,alternate))/(b-a);
            double dp=v[upper].x-v[lower].x;
            double friction=.5*(v[upper].y+v[lower].y);
            double ep=std::abs(dp-12.*m)*f.area,et=std::abs(friction-2.*odd*m)*f.area;
            p+=ep;tau+=et;sumP+=dp*f.area;sumT+=friction*f.area;area+=f.area;
            if(a>=.03125) {pa+=ep;ta+=et;}
            pairs++;
        }
        closeTo(area,.5,1.e-12,"slit area");
        double scale=strength*visc*tractionIntegral(radius,alternate),shear=2.*odd*scale;
        answer={p/(12.*scale),tau/std::abs(shear),sumP/(12.*scale)-1.,sumT/shear-1.};
        std::cout<<"n="<<n<<" levels="<<levels<<" recovery="<<recovery<<" step="<<j*steps
                 <<" dt="<<dt<<" groups="<<part.count<<" pairs="<<pairs
                 <<" jump_l1="<<answer.jump<<" shear_l1="<<answer.shear
                 <<" jump_signed="<<answer.totalJump<<" shear_signed="<<answer.totalShear
                 <<" away_p="<<pa/(12.*scale)<<" away_tau="<<ta/std::abs(shear)
                 <<" radius="<<support<<" disk="<<disk<<" alternate="<<alternate<<" warm="<<predict
                 <<" step_ms="<<measured<<" it="<<double(iterations)/steps<<'\n';
        require(std::isfinite(p+tau+sumP+sumT),"invalid slit load");
    }
    return answer;
}
}

int main(int argc,char** argv) {
    std::cout<<std::unitbuf<<std::setprecision(10);
    gpu::DeviceArray<double> error(threads);
    double peak=0.;
    for(bool alternate:{false,true}) {
        checkSource<<<1,threads>>>(error.data(),Slit{alternate});
        for(auto e:error.download()) {
            require(std::isfinite(e),"nonfinite source");
            peak=std::max(peak,e);
        }
    }
    std::cout<<"source_fd="<<peak<<'\n';
    require(peak<1.e-7,"slit source");
    if(argc==2 && std::string_view(argv[1])=="relax") {
        auto coarse=run(8,1,200,.0004,true);
        auto fine=run(16,1,800,.0001,true);
        require(fine.jump<coarse.jump && fine.shear<coarse.shear,"slit refinement");
        run(16,1,800,.0001,false);
        run(16,2,1600,.00005,true);
    } else if(argc==2 && std::string_view(argv[1])=="enrich") {
        for(int disk:{0,1})for(double r:{0.,.17,.235})run(16,1,800,.0001,true,r,disk);
    } else if(argc==2 && std::string_view(argv[1])=="holdout") {
        for(double r:{0.,.17,.235})run(16,1,800,.0001,true,r,1,true);
    } else if(argc==2 && std::string_view(argv[1])=="timing") {
        for(int i=0;i<3;i++)for(bool warm:{false,true})run(16,1,64,.0001,true,.235,0,false,warm);
    } else {
        require(argc==1,"use relax, enrich, holdout or timing");
        for(int n:{4,8,16})for(bool recovery:{false,true})run(n,1,4,1.e-5,recovery);
        auto exact=run(8,1,4,1.e-5,true,radius);
        require(exact.jump<1.e-4 && exact.shear<1.e-5,"representable slit field");
        auto refined=run(16,1,4,1.e-5,true,.235,1);
        require(refined.jump<.05 && refined.shear<.01,"independent cutoff");
    }
}
