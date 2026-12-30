#include "ring_fixture.cuh"
#include "three/sharp/advance.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <string_view>

using namespace sharp_test;
using arborflow::Dual;

namespace {
constexpr double nu=.0012;
__device__ inline double logarithm(double a) {return log(a);}
__device__ inline Dual logarithm(Dual a) {return {log(a.v),a.d/a.v};}

template<class T> struct Profile {
    Rings<T> ring;
    double speed,gravity;
    __device__ Vec<T> velocity(Vec<T> x,double) const {
        auto d=x-ring.centre;
        d[ring.axis]=0.;
        T a=ring.radius[0],b=ring.radius[ring.layers],s=dot(d,d);
        Vec<T> u{};
        u[ring.axis]=speed*(b*b-s-(b*b-a*a)*logarithm(b*b/s)/logarithm(b*b/(a*a)));
        return u;
    }
    __device__ Vec<T> rate(Vec<T>,double) const {return {};}
    __device__ Vec<T> force(Vec<T> x,double) const {
        auto f=(x-ring.centre)*gravity;
        f[ring.axis]=4.*nu*speed;
        return f;
    }
};

template<class T>
__global__ void sampleVolume(Space<T> s,const Field<T>* field,Profile<T> data,double2* result) {
    int i=blockIdx.x,k=threadIdx.x,c=s.domain.group[i],axis=s.domain.mesh.axis;
    auto& cell=s.domain.mesh.cells[i];
    auto& a=s.mass[c];
    auto d=directions(a.chart,*s.frame);
    double2 r{};
    for(int j=0;j<cell.count;j++) {
        int id=cell.face[j];
        auto& f=s.domain.mesh.faces[abs(id)-1];
        if(value(f.normal[axis])*(id>0?1.:-1.)<.5)continue;
        for(int h=0;h<f.tiles;h++) {
            auto q=f.samples[64*h+k];
            constexpr double z[]={.06943184420297371,.33000947820757187,.6699905217924281,.9305681557970262};
            constexpr double w[]={.17392742256872693,.32607257743127307,.32607257743127307,.17392742256872693};
            for(int l=0;l<4;l++) {
                auto x=q.x;
                x[axis]=x[axis]-(id<0?f.shift[axis]:0.)-cell.height*z[l];
                auto u=evaluate(field[c],a.chart.local(x),d,a.cubic).u;
                auto v=data.velocity(x,0.);
                double weight=value(q.weight)*cell.height*w[l];
                r.x+=weight*value(dot(u-v,u-v));r.y+=weight*value(dot(v,v));
            }
        }
    }
    result[i*64+k]=r;
}

struct Error {
    double velocity,pressure,slope,shear,peak,gap;
    double inner,innerPressure,dInner,dInnerPressure;
};
template<class T>
Error run(int n,int axis,T x,T y,std::vector<T> r,double speed,int steps,double dt,
          bool recovery=true,double threshold=.2,bool rotating=false,RingBand band=RingBand::Quadratic) {
    using Clock=std::chrono::steady_clock;
    RingSpace<T> grid(n,axis,x,y,r,true,2,threshold,rotating,false,band);
    auto s=grid.s;
    auto& m=s.domain;
    double gravity=.37;
    Profile<T> data{grid.channel.rings,speed,gravity};
    arborflow::three::sharp::Gradient<T> g;
    auto op=g.build(s,recovery);
    Advance<T> flow(op,{nu,0.});
    flow.initialize(data,0.);
    gpu::check(cudaDeviceSynchronize(),"initialize annulus");
    auto start=Clock::now();
    for(int i=0;i<steps;i++)flow.step(data,i*dt,dt);
    gpu::check(cudaDeviceSynchronize(),"advance annulus");
    double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    Loads<T> loads;
    flow.pressure(data,steps*dt,&loads);
    gpu::DeviceArray<Field<T>> field(m.count);
    reconstruct(s,flow.velocity(),field.data());
    gpu::DeviceArray<double2> integral(m.mesh.count*64);
    sampleVolume<<<m.mesh.count,64>>>(s,field.data(),data,integral.data());
    double error=0.,norm=0.;
    for(auto q:integral.download()) {error+=q.x;norm+=q.y;}
    auto faces=copy(m.mesh.faces,m.mesh.faceCount);
    auto load=copy(loads.faces(),m.mesh.faceCount);
    auto groups=copy(m.groups,m.count);
    auto cells=copy(loads.cells(),m.count);
    double a=Dual(r.front()).v,b=Dual(r.back()).v,C=(b*b-a*a)/std::log(b/a);
    double shear=0.,exact=0.,p=0.,slope=0.,peak=0.,gap=0.,free=0.,area=0.;
    double inner=0.,dInner=0.,innerP=0.,dInnerP=0.;
    for(int i=0;i<m.mesh.faceCount;i++) {
        auto& f=faces[i];
        if(f.boundary!=Boundary::Lower && f.boundary!=Boundary::Upper)continue;
        double sign=f.boundary==Boundary::Lower?-1.:1.;
        double R=sign<0?a:b,W=Dual(f.area).v;
        double want=-nu*speed*sign*(-2*R+C/R);
        double stress=Dual(load[i].shear[axis]).v;
        if(sign<0) {
            auto A=Dual(f.area),s=Dual(load[i].shear[axis]),z=Dual(load[i].pressure);
            inner+=A.v*s.v;innerP+=A.v*z.v;
            dInner+=A.d*s.v+A.v*s.d;
            dInnerP+=A.d*z.v+A.v*z.d;
        }
        double dp=Dual(load[i].pressure).v-gravity*.5*(R*R-.5*(a*a+b*b));
        double dg=Dual(load[i].normalDerivative).v-gravity*sign*R;
        p+=W*dp*dp;slope+=W*dg*dg;
        shear+=W*std::pow(stress-want,2);
        peak=std::max(peak,std::abs(stress-want));
        exact+=W*want*want;area+=W;
    }
    for(int i=0;i<m.count;i++) {
        auto& v=cells[i];
        for(int j=0;j<3;j++) {
            double e=Dual(v.body[j]).v-Dual(v.rate[j]).v-Dual(v.openFlux[j]).v-Dual(v.wall[j]).v;
            if(!groups[i].wall)free=std::max(free,std::abs(e));
            else if(j==axis)gap+=std::abs(e);
        }
    }
    Error e{sqrt(error/(speed?norm:1.)),sqrt(p/area),sqrt(slope/area),
            sqrt(shear/(speed?exact:1.)),peak,gap/(speed?sqrt(exact*area):1.),
            inner,innerP,dInner,dInnerP};
    std::cout<<"n="<<n<<" axis="<<axis<<" groups="<<m.count<<" speed="<<speed
             <<" recovery="<<recovery<<" threshold="<<threshold<<" steps="<<steps<<" dt="<<dt<<" u="<<e.velocity
             <<" p_rms="<<e.pressure<<" dpdn_rms="<<e.slope<<" shear="<<e.shear<<" peak_abs="<<e.peak
             <<" gap="<<e.gap<<" free="<<free<<" iter="<<flow.stats().steps<<" ms_step="<<ms/steps<<'\n';
    require(std::isfinite(e.velocity+e.shear+e.pressure+e.slope+e.gap) && free<1.e-10,"annulus motion");
    if(!speed && recovery)require(e.velocity<1.e-9 && e.pressure<1.e-7 && e.slope<1.e-5,"radial pressure balance");
    return e;
}

void shape(bool rotating,RingBand band) {
    std::vector<Dual> rings{{.1871,.04},{.224,-.02},{.261,.014},{.32,.009},{.361,.03},{.421,-.03}};
    auto ad=run<Dual>(8,2,{.49,.12},{.503,-.07},rings,8.,4,.000025,true,.2,rotating,band);
    auto solve=[&](double h) {
        std::vector<double> r;
        for(auto a:rings)r.push_back(a.v+h*a.d);
        return run(8,2,.49+.12*h,.503-.07*h,r,8.,4,.000025,true,.2,rotating,band);
    };
    for(double h:{1.e-5,2.e-6}) {
        auto a=solve(-h),b=solve(h);
        double shear=(b.inner-a.inner)/(2*h),pressure=(b.innerPressure-a.innerPressure)/(2*h);
        std::cout<<"h="<<h<<" axial="<<ad.dInner<<" fd="<<shear<<" pressure="<<ad.dInnerPressure
                 <<" fd="<<pressure<<'\n';
        require(std::abs(shear-ad.dInner)<1.e-4*std::abs(shear)
             && std::abs(pressure-ad.dInnerPressure)<1.e-4*std::abs(pressure),"ring shape derivative");
    }
}
}

int main(int argc,char** argv) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    if(argc>1 && std::string_view(argv[1])=="duration") {
        for(double threshold:{.2,.3,.4,.5}) {
            constexpr double h=.005;
            int count=threshold==.2?320:threshold==.3?200:threshold==.4?128:80;
            auto e=run(24,2,.5,.5,std::vector<double>{.1871,.1871+h,.1871+3*h,.421-3*h,.421-h,.421},
                       8.,count,.004/count,true,threshold);
            require(e.velocity<.003 && e.shear<.01 && e.slope<.0001,"annulus long step stability");
        }
        return 0;
    }
    if(argc>1 && std::string_view(argv[1])=="support") {
        for(double threshold:{.2,.3,.4,.5})for(int steps:{32,8}) {
            constexpr double h=.005;
            run(24,2,.5,.5,std::vector<double>{.1871,.1871+h,.1871+3*h,.421-3*h,.421-h,.421},
                8.,steps,.0004/steps,true,threshold);
        }
        return 0;
    }
    if(argc>1 && std::string_view(argv[1])=="steps") {
        for(int n:{24,16})for(int steps:{1,8,16,32,64}) {
            double h=.12/n;
            run(n,2,.5,.5,std::vector<double>{.1871,.1871+h,.1871+3*h,.421-3*h,.421-h,.421},
                8.,steps,steps==1?1.e-8:.0004/steps);
        }
        return 0;
    }
    std::vector<double> radii{.1871,.224,.261,.32,.361,.421};
    run(4,0,.5,.5,radii,0.,2,.0001);
    run(8,2,.49,.503,radii,0.,2,.0001);
    for(int n:{4,8}) {
        auto e=run(n,2,.5,.5,radii,8.,4,.0001);
        require(e.velocity<.005 && e.shear<.015 && e.pressure<1.e-6,"coarse annulus");
    }
    for(auto band:{RingBand::Quadratic,RingBand::TangentialCubic})for(bool rotating:{false,true})
        shape(rotating,band);
    Error previous{};
    if(argc>1)for(int n:{8,12,16,24}) {
        double h=.12/n;
        auto e=run(n,2,.5,.5,std::vector<double>{.1871,.1871+h,.1871+3*h,.421-3*h,.421-h,.421},8.,32,.0000125);
        if(n>8)require(e.velocity<previous.velocity && e.shear<previous.shear && e.gap<previous.gap,
                       "annular flow refinement");
        previous=e;
    }
}
