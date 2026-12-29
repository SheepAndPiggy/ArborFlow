#include "regions.cuh"
#include "three/sharp/translation.cuh"
#include "check.hpp"
#include <chrono>
#include <iomanip>

using namespace sharp_test;
namespace {
constexpr double low=.221,high=.779,H=high-low,nu=.0005,speed=.32,amplitude=.14;
constexpr double period=.032,omega=2.*pi/period,k=pi/H;

struct Sine {
    __device__ Translation<double> pose(double t) const {
        double d=amplitude*sin(omega*t+.41);
        return {{0.,0.,d},{0.,0.,amplitude*omega*cos(omega*t+.41)},{0.,0.,-d*omega*omega}};
    }
    __device__ Point velocity(Point x,double t) const {
        return pose(t).velocity+Point{speed*cos(omega*t)*sin(k*(x.z-low)),0.,0.};
    }
    __device__ Point rate(Point x,double t) const {
        return pose(t).acceleration+Point{-speed*omega*sin(omega*t)*sin(k*(x.z-low)),0.,0.};
    }
    __device__ Point force(Point x,double t) const {
        double a=speed*(-omega*sin(omega*t)+nu*k*k*cos(omega*t));
        return {a*sin(k*(x.z-low)),0.,0.};
    }
};
struct Metrics {
    double wall=0.,local=0.,pressure=0.,jump=0.,momentum=0.,energy=0.,correction=0.;
    double real=0.,imag=0.,advance=0.,rezone=0.;
    int events=0;
};

// Exact relative velocity u_x=B(t) sin(k(z-d(t)-lo)), with B crossing
// zero twice per period. Normalize by peak shear, never a near-zero value.
double inspect(TranslatingSlab<double>& flow,Loads<double>& loads,Metrics* err) {
    flow.pressure(Sine{},loads);
    auto v=flow.view();
    auto& m=v.region.fluid;
    auto traces=copy(loads.faces(),m.faceCount);
    auto faces=copy(m.faces,m.faceCount);
    double theta=omega*flow.time(),p0=amplitude*omega*omega*H*.5;
    double sum=0.,area=0.,upper=0.,local=0.;
    for(int j=0;j<m.faceCount;j++) {
        auto type=faces[j].boundary;
        if(type!=Boundary::Lower && type!=Boundary::Upper)continue;
        auto& f=traces[j];
        double a=faces[j].area;
        if(type==Boundary::Upper)upper+=a*f.pressure;
        double tau=f.shear.x/(nu*k*speed);
        area+=a;sum+=a*tau;
        local+=a*std::pow(tau-cos(theta),2);
        if(err) {
            double ref=(type==Boundary::Upper ? 1.:-1.)*sin(theta+.41);
            err->pressure=std::max(err->pressure,std::abs(f.pressure/p0-ref));
        }
    }
    closeTo(area,2.,1.e-11,"lost plate");
    if(err) {
        double value=sum/area;
        err->wall+=std::pow(value-cos(theta),2);
        err->local+=local/area;
        err->real+=value*cos(theta);
        err->imag-=value*sin(theta);
        auto u=copy(v.relative,v.space.domain.count*nodes);
        double energy=0.;
        for(auto a:u)energy+=a.x*a.x+a.y*a.y+a.z*a.z;
        err->energy=std::max(err->energy,std::abs(2.*energy/(speed*speed*H)-std::pow(cos(theta),2)));
    }
    return upper/p0;
}

void test(int n,int steps,int every) {
    using P=octree::PeriodicAxes;
    using Clock=std::chrono::steady_clock;
    double depth=.10/n;
    Stack<double> stack(n,1,{0.,0.,1.},{low,low+depth,low+3*depth,high-3*depth,high-depth,high},P::X|P::Y);
    auto tree=stack.tree.deviceView();
    auto table=stack.patches.build(tree);
    TranslatingSlab<double> flow(stack.region.slab,{1.,0.,0.},2,{nu,0.},true,true);
    flow.initialize(tree,table,Sine{});
    gpu::check(cudaDeviceSynchronize(),"start sine");
    Loads<double> loads;
    Metrics m;
    for(int i=1;i<=steps;i++) {
        auto start=Clock::now();
        flow.step(Sine{},period/steps);
        gpu::check(cudaDeviceSynchronize(),"sine step");
        m.advance+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if(every && i%every==0) {
            double p=inspect(flow,loads,nullptr);
            start=Clock::now();
            auto map=flow.rezone(tree,table,Sine{});
            gpu::check(cudaDeviceSynchronize(),"sine transfer");
            m.rezone+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            m.events+=map.contact;
            m.jump=std::max(m.jump,std::abs(inspect(flow,loads,&m)-p));
            auto report=copy(flow.report(),1).front();
            for(int j=0;j<3;j++)m.momentum=std::max(m.momentum,std::abs(report.remainingGap[j]));
            m.correction+=std::abs(report.mappedEnergy-report.finalEnergy);
        } else inspect(flow,loads,&m);
    }
    double mag=2.*hypot(m.real,m.imag)/steps,phase=atan2(m.imag,m.real);
    std::cout<<"roots="<<n<<" steps="<<steps<<" every="<<every<<" events="<<m.events
             <<" wall="<<sqrt(2.*m.wall/steps)<<" local="<<sqrt(2.*m.local/steps)
             <<" amplitude="<<mag<<" phase="<<phase<<" pressure="<<m.pressure
             <<" jump="<<m.jump<<" momentum="<<m.momentum<<" energy="<<m.energy
             <<" projected_delta="<<m.correction<<" ms_step="<<m.advance/steps
             <<" ms_transfer_amortized="<<m.rezone/steps<<'\n';
    require(std::isfinite(mag+phase+m.local+m.energy+m.pressure) && m.momentum<1.e-9,"invalid oscillation");
    require(std::abs(mag-1.)<.008 && std::abs(phase)<.005 &&
            sqrt(2.*m.local/steps)<.008 && m.energy<1.e-4,"oscillatory shear or energy");
    require(m.pressure<1.e-6 && m.jump<1.e-7,"oscillatory pressure jump");
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    for(int every:{0,1,4})test(2,32,every);
    if(argc>1)for(int n:{2,4,6})for(int every:{0,1,4,16})test(n,64,every);
}
