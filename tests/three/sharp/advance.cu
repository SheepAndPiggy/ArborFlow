#include "fixture.cuh"
#include "three/sharp/advance.cuh"
#include "check.hpp"
#include <chrono>
#include <iomanip>

using namespace sharp_test;
using arborflow::Dual;
namespace {
constexpr double low=.173,high=1.19,nu=.0008,endTime=.001,omega=2.5/endTime;
constexpr Point normal{2./7,3./7,6./7};
struct Ramp {
    bool incompatible=false;
    __device__ Point velocity(Point x,double t) const {
        if(incompatible && fabs(t-1.05*endTime)<.001*endTime)return x;
        double a=(x.z-low)*(high-x.z);
        return {a*(1.+sin(omega*t)),a*(.3-cos(omega*t)),0.};
    }
    __device__ Point rate(Point x,double t) const {
        double a=omega*(x.z-low)*(high-x.z);
        return {a*cos(omega*t),a*sin(omega*t),0.};
    }
    __device__ Point force(Point x,double t) const {
        return rate(x,t)+Point{2.*nu*(1.+sin(omega*t)),2.*nu*(.3-cos(omega*t)),.32+.1*sin(omega*t)};
    }
};

double norm(const std::vector<Point>& u,const std::vector<Point>& v) {
    double a=0.;
    for(std::size_t i=0;i<u.size();i++)for(int j=0;j<3;j++)a+=std::pow(u[i][j]-v[i][j],2);
    return std::sqrt(a);
}

void timeOrder() {
    Fixture<double> g(2,normal,{low,.26,.83,high},true);
    auto& s=g.space;
    int n=s.domain.count;
    Advance<double> solver(g.op,{nu,0.});
    Ramp ramp;
    solver.initialize(ramp,endTime);
    auto exact=copy(solver.velocity(),n*nodes);
    auto target=copy(solver.pressure(ramp,endTime),np*n);
    auto rate=copy(solver.acceleration(),n*nodes);
    auto mass=copy(s.mass,n);
    double grad=.32+.1*sin(omega*endTime),p0=0.,error=0.;
    auto height=[](Point v){return normal.x*v.x+normal.y*v.y+normal.z*v.z;};
    for(int i=0;i<n;i++) {
        auto& a=mass[i].chart;
        double p=target[np*i]-grad*height(a.origin);
        if(!i)p0=p;
        error=std::max(error,std::abs(p-p0));
        for(int k=1;k<np;k++) {
            double b=0.;
            for(int d=0;d<3;d++)if(k==(1<<d)) {
                auto v=a.grad.e[d];
                b=grad*height(v)/(v.x*v.x+v.y*v.y+v.z*v.z);
            }
            error=std::max(error,std::abs(target[np*i+k]-b));
        }
    }
    std::cout<<"groups="<<n<<" exact_state_pressure_max="<<error<<'\n';
    require(error<1.e-7,"pressure on the exact ramp");
    double previous=0.,lastPressure=0.,lastRate=0.;
    for(int steps:{4,8,16}) {
        solver.initialize(ramp,0.);
        double dt=endTime/steps;
        auto start=std::chrono::steady_clock::now();
        for(int i=0;i<steps;i++)solver.step(ramp,i*dt,dt);
        gpu::check(cudaDeviceSynchronize(),"ramp steps");
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        double du=norm(copy(solver.velocity(),n*nodes),exact);
        auto p=copy(solver.pressure(ramp,endTime),np*n);
        double dp=0.;
        for(int i=0;i<n*np;i++)dp=std::max(dp,std::abs(p[i]-target[i]));
        double da=norm(copy(solver.acceleration(),n*nodes),rate);
        double order=previous ? log2(previous/du):0.;
        std::cout<<"steps="<<steps<<" dt="<<dt<<" L2="<<du<<" order="<<order
                 <<" dp="<<dp<<" da="<<da<<" ms_step="<<ms/steps<<'\n';
        require(std::isfinite(du+dp+da) && (!previous || order>2.65),"ramp temporal convergence");
        require(!previous || (dp*6.<lastPressure && da*6.<lastRate),"pressure or acceleration order");
        previous=du;lastPressure=dp;lastRate=da;
    }
    auto state=copy(solver.velocity(),n*nodes);
    solver.enablePressurePrediction();
    solver.initialize(ramp,0.);
    for(int i=0;i<16;i++) {
        solver.step(ramp,endTime*i/16,endTime/16);
        if(!i)require(!solver.predictedStages(),"prediction on first step");
        if(i==9)solver.pressure(ramp,endTime*(i+1)/16);
    }
    double difference=norm(copy(solver.velocity(),n*nodes),state);
    std::cout<<"predicted="<<solver.predictedStages()<<" delta="<<difference<<'\n';
    require(solver.predictedStages() && difference<1.e-10,"ramp with pressure prediction");
    state=copy(solver.velocity(),n*nodes);
    bool failed=false;
    try {solver.step(Ramp{true},endTime,endTime*.1);}
    catch(const std::runtime_error&){failed=solver.stats().status==-2;}
    require(failed && norm(copy(solver.velocity(),n*nodes),state)==0.,"failed second stage changed state");
    solver.step(ramp,endTime,endTime*.1);
    require(!solver.predictedStages(),"prediction survived rejection");
    solver.step(ramp,1.1*endTime,endTime*.05);
    require(!solver.predictedStages(),"prediction survived step size change");
    std::cout<<"rollback=ok\n";
}

// A polynomial stream function gives nonzero normal flow off both walls.
// Vorticity, advection and WALE are active. The geometry changes between
// trajectories, while each trajectory lives on its fixed mesh.
template<class T> struct Vortex {
    T lo,hi;
    __device__ Vec<T> velocity(Vec<T> x,double) const {
        T h=(x.z-lo)*(hi-x.z),d=lo+hi-2.*x.z;
        return {(1.+.47*x.y+2.*d*x.x)*h,(-.3-.54*x.x)*h,-h*h};
    }
    __device__ Vec<T> rate(Vec<T>,double) const {return {};}
    __device__ Vec<T> force(Vec<T>,double t) const {return {.1,.07,.32+.1*sin(t)};}
};

template<class T> struct Result {
    std::vector<Vec<T>> u;
    std::vector<T> p;
    std::vector<Exchange<T>> flux;
    std::vector<int> groups;
    std::vector<Facet<T>> faces;
};

template<class T>
Result<T> solve(Vec<T> n,T a,T b,T c,T d,T viscosity,T cw,bool recovery) {
    Fixture<T> g(2,n,{a,b,c,d},true,octree::PeriodicAxes::None,recovery);
    auto& m=g.space.domain;
    Advance<T> solver(g.op,{viscosity,cw});
    solver.enablePressurePrediction();
    Vortex<T> v{a,d};
    solver.initialize(v,0.);
    double dt=5.e-5;
    for(int i=0;i<2;i++)solver.step(v,dt*i,dt);
    auto p=solver.pressure(v,2*dt);
    return {copy(solver.velocity(),m.count*nodes),copy(p,m.count*np),
            copy(solver.exchanges(),m.mesh.faceCount),copy(m.group,m.mesh.count),copy(m.mesh.faces,m.mesh.faceCount)};
}
struct Error {
    double diff=0.,exact=0.;
    void add(Dual a,double b,double c,double h) {
        double fd=(c-b)/(2*h);
        diff+=std::pow(a.d-fd,2);
        exact+=fd*fd;
    }
    double relative() const {return sqrt(diff/exact);}
};

void derivative(bool recovery) {
    auto ad=solve<Dual>({{2./7,-3./7},{3./7,2./7},6./7},{low,.1},{.26,.1},{.83,.1},{high,.1},
                        {nu,.001},{.5,.2},recovery);
    auto run=[recovery](double t) {
        double x=cos(t),y=sin(t),r=.1*t;
        return solve<double>({(2*x-3*y)/7,(3*x+2*y)/7,6./7},low+r,.26+r,.83+r,high+r,nu+.001*t,.5+.2*t,recovery);
    };
    for(double h:{1.e-5,2.e-6}) {
        auto a=run(-h),b=run(h);
        require(a.groups==ad.groups && ad.groups==b.groups,"changed aggregation");
        require(ad.faces.size()==a.faces.size() && ad.faces.size()==b.faces.size(),"changed faces");
        Error u,p,f,wall;
        for(std::size_t i=0;i<ad.u.size();i++)for(int j=0;j<3;j++)
            u.add(ad.u[i][j],a.u[i][j],b.u[i][j],h);
        for(std::size_t i=0;i<ad.p.size();i++)p.add(ad.p[i],a.p[i],b.p[i],h);
        for(std::size_t i=0;i<ad.flux.size();i++)for(int j=0;j<3;j++) {
            f.add(ad.flux[i].momentum[j],a.flux[i].momentum[j],b.flux[i].momentum[j],h);
            auto type=ad.faces[i].boundary;
            if(j!=2 && (type==Boundary::Lower || type==Boundary::Upper)) {
                auto z=ad.flux[i].momentum[j],area=ad.faces[i].area;
                Dual shear{z.v/area.v,(z.d-z.v/area.v*area.d)/area.v};
                wall.add(shear,a.flux[i].momentum[j]/a.faces[i].area,b.flux[i].momentum[j]/b.faces[i].area,h);
            }
        }
        std::cout<<"recovery="<<recovery<<" h="<<h<<" du="<<u.relative()<<" dp="<<p.relative()<<" dflux="<<f.relative()
                 <<" dwall_shear="<<wall.relative()<<'\n';
        require(wall.relative()<1.e-4,"wall shear derivative");
        require(u.relative()<1.e-5 && p.relative()<1.e-4 && f.relative()<1.e-4,"full-step derivative");
    }
}
}

int main() {
    std::cout<<std::unitbuf<<std::setprecision(9);
    timeOrder();
    derivative(false);
    derivative(true);
}
