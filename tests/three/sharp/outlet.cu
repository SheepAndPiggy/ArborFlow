#include "sharp/cylinder_wake.cuh"
#include "fixture.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>

using namespace sharp_test;
using namespace cylinder;
using arborflow::Dual;
namespace {
// Along the diagnostic ray the wall factor is positive. Elsewhere
// u=(x-xr)(1+z^2) is exactly in both the radial and outer spaces.
__global__ void artificialWake(Space<double> s,Field<double>* field,double xr) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=s.domain.count)return;
    auto& m=s.mass[c];
    auto& f=field[c];
    f.lift=m.lift;
    int k=m.first();
    auto& a=m.chart;
    int z=fabs(a.grad.e[1].z)>0.?1:2;
    double h=1./a.grad.e[z].z;
    int stride=z==1?3:9;
    for(int i=0;i<3;i++) {
        double b=i==0?1.+a.origin.z*a.origin.z:i==1?2.*a.origin.z*h:h*h;
        f.coefficient[k+i*stride].x=(a.origin.x-xr)*b;
        for(int j=0;j<3;j++)if(j!=z) {
            auto v=a.grad.e[j];
            f.coefficient[k+i*stride+(j==0?1:j==1?3:9)].x=b*v.x/dot(v,v);
        }
    }
    for(auto& u:f.coefficient)u.y=2.*u.x;
}
void testWake() {
    Domain<double> domain(4,1,{radius,.067,.084,3.},.4,true);
    auto s=domain.op.space;
    gpu::DeviceArray<Field<double>> field(s.domain.count);
    gpu::DeviceArray<WakePoint> line(probes);
    gpu::DeviceArray<Wake> stats(1);
    for(double d:{-.1,.084637,.5}) {
        field.fillBytes(0);
        artificialWake<<<blocks(s.domain.count),threads>>>(s,field.data(),cx+radius+d);
        centreline<<<blocks(probes),threads>>>(domain.tree.deviceView(),s,field.data(),
                                               domain.radiusTable.data(),3,line.data());
        measureWake<<<1,threads>>>(line.data(),stats.data());
        auto w=stats.download()[0];
        closeTo(w.probeV,2.*(.5-cx-radius-d)*(1.+span*span/3.),1.e-12,"wake velocity at x=0.5");
        require(w.pockets==int(d>0.),"wake count");
        closeTo(w.length,d<0.?0.:d>.4?-1.:d,1.e-12,"wake exit");
        if(d>0. && d<.4) {
            closeTo(w.jump,spacing*(1.+span*span/3.),1.e-12,"span integration");
            require(!w.crossesGroup,"smooth zero on group change");
        }
        std::cout<<"wake="<<d<<" length="<<w.length<<" pockets="<<w.pockets<<" du="<<w.jump<<'\n';
    }
}

template<class T> struct Hydrostatic {
    T g;
    __device__ Vec<T> velocity(Vec<T>,double) const {return {};}
    __device__ Vec<T> rate(Vec<T>,double) const {return {};}
    __device__ Vec<T> force(Vec<T>,double) const {return {g,0.,0.};}
};

template<class T> struct Sensitivity {
    std::vector<int> groups,arcs;
    std::vector<FaceLoad<T>> wall;
};

template<class T>
Sensitivity<T> perturbed(const std::vector<T>& radii,Penalty method,double atol) {
    Domain<T> domain(4,1,radii,.4,true,true);
    auto& m=domain.op.space.domain;
    Advance<T> solver(domain.op,{viscosity,0.,Diffusion::Laplace,method});
    solver.setStageAbsoluteTolerance(atol);
    solver.enablePressurePrediction();
    Inlet<T> inlet{.3,radii.front()};
    solver.initialize(inlet,0.);
    constexpr double dt=2.e-5;
    for(int i=0;i<4;i++)solver.step(inlet,i*dt,dt);
    Loads<T> loads;
    solver.pressure(inlet,4*dt,&loads);
    auto faces=copy(m.mesh.faces,m.mesh.faceCount);
    auto values=copy(loads.faces(),m.mesh.faceCount);
    Sensitivity<T> result;
    result.groups=copy(m.group,m.mesh.count);
    for(int i=0;i<m.mesh.faceCount;i++)if(faces[i].boundary==Boundary::Lower) {
        result.arcs.push_back(i);
        result.wall.push_back(values[i]);
    }
    return result;
}

void shape(Penalty method,double atol) {
    constexpr double r=.0501,d=.02;
    auto ad=perturbed<Dual>({{r,d},{r+.017,d},{r+.034,d},3.},method,atol);
    auto solve=[&](double h) {
        return perturbed<double>({r+h*d,r+.017+h*d,r+.034+h*d,3.},method,atol);
    };
    for(double h:{4.e-4,2.e-4,1.e-4,1.e-5,2.e-6}) {
        if(atol==1.e-12 && h>1.e-5)continue;
        auto a=solve(-h),b=solve(h);
        require(!ad.arcs.empty() && ad.groups==a.groups && a.groups==b.groups &&
                ad.arcs==a.arcs && a.arcs==b.arcs,"changing cut signature");
        double error[4]{},total[4]{};
        auto check=[&](int k,Dual v,double left,double right) {
            double fd=(right-left)/(2.*h);
            total[k]+=fd*fd;error[k]+=(v.d-fd)*(v.d-fd);
        };
        for(std::size_t i=0;i<ad.wall.size();i++) {
            auto u=ad.wall[i];
            auto x=a.wall[i],y=b.wall[i];
            check(0,u.pressure,x.pressure,y.pressure);
            check(1,u.normalDerivative,x.normalDerivative,y.normalDerivative);
            for(int j=0;j<3;j++) {
                check(2,u.shear[j],x.shear[j],y.shear[j]);
                check(3,u.flux[j],x.flux[j],y.flux[j]);
            }
        }
        std::cout<<"trace="<<(method==Penalty::Trace)<<" stage_atol="<<atol<<" h="<<h<<" arcs="<<ad.arcs.size();
        constexpr const char* names[]{" p="," dpdn="," shear="," force="};
        for(int k=0;k<4;k++)std::cout<<names[k]<<sqrt(error[k]/total[k]);
        std::cout<<'\n';
        for(int k=0;k<4;k++)require(error[k]<1.e-8*total[k],"arc shape derivative");
        if(atol<1.e-12 && h<=1.e-5)
            for(int k=0;k<4;k++)require(error[k]<2.5e-11*total[k],"tight stage derivative");
    }
}

template<class T>
void test(T r,T g,bool recovery,bool rotating=false) {
    Domain<T> domain(4,1,{r,.067,.093,3.},.35,recovery,rotating);
    auto op=domain.op;
    auto& m=op.space.domain;
    Advance<T> solver(op,{viscosity,0.,Diffusion::Laplace});
    solver.enablePressurePrediction();
    Hydrostatic<T> data{g};
    solver.initialize(data,0.);
    solver.step(data,0.,.0001);
    solver.step(data,.0001,.0001);
    solver.step(data,.0002,.0001);
    require(solver.predictedStages()==3,"hydrostatic stage history");
    Loads<T> loads;
    solver.pressure(data,.0003,&loads);
    auto pressure=copy(loads.faces(),m.mesh.faceCount);
    auto face=copy(m.mesh.faces,m.mesh.faceCount);
    auto groups=copy(m.groups,m.count);
    auto b=copy(loads.cells(),m.count);
    double area=0.,w=0.,error=0.,de=0.,balance=0.,lengthOut=0.;
    for(int i=0;i<m.count;i++) {
        auto& a=b[i];
        for(int j=0;j<3;j++)
            balance=std::max(balance,std::abs(Dual(a.body[j]).v-Dual(a.rate[j]).v
                            -Dual(a.openFlux[j]).v-Dual(a.wall[j]).v));
        area+=Dual(groups[i].volume).v/span;
    }
    for(int i=0;i<m.mesh.faceCount;i++) {
        Dual p=pressure[i].pressure,x=face[i].centre.x;
        if(face[i].boundary==Boundary::Outflow)lengthOut+=Dual(face[i].area).v/span;
        if(face[i].left>=0 && face[i].right>=0 && face[i].shift.z==0.)continue;
        error=std::max(error,std::abs(p.v-Dual(g).v*(x.v-length)));
        de=std::max(de,std::abs(p.d-Dual(g).d*(x.v-length)-Dual(g).v*x.d));
    }
    for(auto a:copy(solver.velocity(),m.count*nodes))for(int j=0;j<3;j++)w+=std::pow(Dual(a[j]).v,2);
    std::cout<<"groups="<<m.count<<" recovery="<<recovery<<" rotating="<<rotating<<" area="<<area<<" outlet="<<lengthOut
             <<" u="<<sqrt(w)<<" pressure="<<error<<" dp="<<de<<" balance="<<balance
             <<" steps="<<solver.stats().steps<<'\n';
    closeTo(area,length*height-pi*Dual(r).v*Dual(r).v,1.e-11,"missing exterior volume");
    closeTo(lengthOut,height,1.e-12,"missing outflow");
    require(error<1.e-7 && de<1.e-5 && balance<1.e-8 && w<1.e-18,"absolute pressure boundary");
    bool rejected=false;
    try {solver.pressure(data,.0003,&loads,1.);}
    catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"second pressure gauge on outlet");
    Inlet<T> inlet{.3,r};
    solver.initialize(inlet,0.);
    solver.step(inlet,0.,.0001);
    require(!solver.predictedStages(),"history survived reinitialization");
    solver.pressure(inlet,.0001,&loads);
    auto exchange=copy(solver.exchanges(),m.mesh.faceCount);
    double in=0.,out=0.,wall=0.;
    for(int i=0;i<m.mesh.faceCount;i++) {
        auto a=face[i];
        double h=Dual(exchange[i].mass).v;
        if(a.boundary==Boundary::Outflow)out+=h;
        else if(a.boundary==Boundary::Box)in+=h;
        else if(a.boundary!=Boundary::Interior)wall+=std::abs(h);
    }
    std::cout<<"inlet="<<in<<" outlet="<<out<<" wall="<<wall<<" imbalance="<<in+out<<'\n';
    closeTo(in,-.2*height*span,1.e-11,"inlet");
    require(std::abs(in+out)<1.e-10 && wall<1.e-12,"mass outflow");
}
}

int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    testWake();
    test<double>(radius,.37,false);
    test<double>(radius,.37,true);
    test<Dual>({.0501,.02},{.37,-.21},true);
    test<Dual>({.0501,.02},{.37,-.21},true,true);
    shape(Penalty::Area,1.e-12);
    shape(Penalty::Trace,1.e-12);
    shape(Penalty::Trace,2.e-14);
}
