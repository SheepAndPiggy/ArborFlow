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

template<class T>
void test(T r,T g,bool recovery) {
    Domain<T> domain(4,1,{r,.067,.093,3.},.35,recovery);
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
    std::cout<<"groups="<<m.count<<" recovery="<<recovery<<" area="<<area<<" outlet="<<lengthOut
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
}
