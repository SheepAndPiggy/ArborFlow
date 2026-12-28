#include "three/channel.cuh"
#include "three/forest.cuh"
#include "check.hpp"
#include <arborflow/three/solver.cuh>
#include <algorithm>
#include <iomanip>
#include <vector>

using namespace arborflow::three;
using arborflow::Dual;
namespace {
__global__ void seed(Grid g,int repeats,Tangent* u) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nodes*g.count) return;
    auto p=g.cells[i/nodes].node(i%nodes);
    double a=2*pi*p.x,b=2*pi*p.y,c=2*pi*repeats*p.z;
    // Nonzero normal velocity and pressure across the z seam.
    u[i]={.3+.14*sin(a)*cos(c),.16*cos(b)*sin(c),.12*sin(a+b)-.07*cos(c)};
}
void initial(Grid g,const Options& o,Tangent* u) {
    seed<<<blocks(nodes*g.count),threads>>>(g,int(o.body.frequency),u);
}
Load load(DifferentiableFlow& q) {
    Load v;
    gpu::check(cudaMemcpy(&v,q.sampleLoad(),sizeof(v),cudaMemcpyDeviceToHost),"periodic force");
    return v;
}
struct State {
    Load force;
    Report info;
    std::vector<Probe<Dual>> samples;
};
State flow(int roots,int z,int repeats) {
    Options o;
    o.grid={roots,3,1,z};
    o.stationaryBoundary=true;
    o.background.x=.3;
    o.viscosity={.002,.001};
    o.drive.x={.012,.02};
    o.body.frequency=repeats;
    o.dt=.0003;
    double span=o.grid.span();
    auto wall=channelPlates();
    for(auto& x:wall.positions) x.z*=span;
    surface::SurfaceData f;
    f.build(wall,{},false);
    Forest grid(o.grid);
    grid.update(f.view());
    DifferentiableFlow q(o,grid.mesh(),initial,stationaryPlates<Dual>);
    require(q.grid().mortarCount>0 && q.grid().span()==span,"refined slab");
    load(q);
    q.advance(5);
    o.grid.layers=2;
    Forest next(o.grid);
    next.update(f.view());
    q.regrid(next.mesh());
    q.advance(7);
    auto report=q.report();
    auto v=load(q);
    require(report.finite && !report.pressure.failures && report.fluxDivergence<1e-8 &&
            v.valid && report.changes==1,"span solve and transfer");
    closeTo(report.volume,.5*span,2.e-13,"channel span volume");
    closeTo(v.fluidVolume.v,report.volume,2.e-13,"load volume");
    auto g=q.grid();
    std::vector<Cell> cells(g.count);
    std::vector<double> a(8*g.count),b(8*g.count);
    gpu::check(cudaMemcpy(cells.data(),g.cells,g.count*sizeof(Cell),cudaMemcpyDeviceToHost),"cells");
    gpu::check(cudaMemcpy(a.data(),q.pressureImpulse(),a.size()*sizeof(double),cudaMemcpyDeviceToHost),"p");
    gpu::check(cudaMemcpy(b.data(),q.pressureTangent(),b.size()*sizeof(double),cudaMemcpyDeviceToHost),"dp");
    long double p=0.,dp=0.;
    for(int i=0;i<g.count;i++) {
        double h=cells[i].h;
        p+=a[8*i]*h*h*h; dp+=b[8*i]*h*h*h;
    }
    closeTo(double(p/span),0.,1.e-13,"slab pressure gauge");
    closeTo(double(dp/span),0.,1.e-13,"slab pressure tangent gauge");
    std::vector<Point> points{{.51,.49,0.},{.51,.49,span},{.51,.49,span+.0001}};
    for(int i=0;i<29;i++) points.push_back({.131+i*.023,.45+i*.004,(.01+i*.035)/repeats});
    gpu::DeviceArray<Point> in;
    in.upload(points);
    gpu::DeviceArray<Probe<Dual>> out(points.size());
    q.sample(in.data(),points.size(),out.data());
    auto probes=out.download();
    for(int i=0;i<int(points.size());i++) require(probes[i].valid.v==(i!=2),"span probe range");
    closeTo(probes[0].pressure.v,probes[1].pressure.v,1.e-13,"periodic pressure");
    for(int j=0;j<3;j++) closeTo(probes[0].velocity[j].v,probes[1].velocity[j].v,1.e-13,"periodic probe");
    return {v,report,probes};
}
void domainChecks() {
    Options o;
    o.grid={10,2,1,3};
    o.immersed=false;
    o.background={.5,-.2,.35};
    o.drive.x={.25,1.};
    o.dt=.0002;
    Forest slab(o.grid);
    DifferentiableFlow q(o,slab.mesh());
    auto before=load(q);
    q.advance(4);
    auto after=load(q);
    require(!before.valid && after.valid,"slab control volume");
    closeTo(after.fluidVolume.v,.3,1.e-13,"non-dyadic span");
    closeTo(after.fluidMomentum.x.v,.3*(.5+o.dt),1.e-13,"momentum with drive");
    closeTo(after.fluidMomentum.x.d,.3*4*o.dt,1.e-13,"drive sensitivity");
    closeTo(after.force.x.v,0.,1.e-10,"unmasked force");
    closeTo(after.force.x.d,0.,1.e-10,"unmasked force sensitivity");
    auto invalid=[](auto attempt) {
        try { attempt(); }
        catch(const std::invalid_argument&) { return true; }
        return false;
    };
    require(invalid([&]{ Flow automatic(o); }),"reject unit-box generator");
    auto cube=o;
    cube.grid.spanRoots=0;
    Forest full(cube.grid);
    require(invalid([&]{ q.regrid(full.mesh()); }),"reject changing span during regrid");
    o.immersed=true;
    require(invalid([&]{ Flow ellipsoid(o,slab.mesh()); }),"reject a unit-box wall");
}
void parity(int n,int z) {
    int repeat=n/z;
    auto x=flow(n,z,repeat),y=flow(n,0,repeat);
    require(x.info.leaves*repeat==y.info.leaves,"repeated octree count");
    double field=0.,tangent=0.,pressure=0.,dpressure=0.;
    for(size_t i=0;i<x.samples.size();i++) {
        auto a=x.samples[i],b=y.samples[i];
        pressure=std::max(pressure,std::abs(a.pressure.v-b.pressure.v));
        dpressure=std::max(dpressure,std::abs(a.pressure.d-b.pressure.d));
        for(int j=0;j<3;j++) {
            field=std::max(field,std::abs(a.velocity[j].v-b.velocity[j].v));
            tangent=std::max(tangent,std::abs(a.velocity[j].d-b.velocity[j].d));
        }
    }
    std::cout<<"span roots="<<z<<"/"<<n<<" leaves="<<x.info.leaves<<"/"<<y.info.leaves
             <<" u="<<field<<" du="<<tangent<<" p="<<pressure<<" dp="<<dpressure<<'\n';
    require(field<1.e-9 && tangent<1.e-9 && pressure<1.e-6 && dpressure<1.e-6,"spanwise equivalence");
    closeTo(repeat*x.info.energy.v,y.info.energy.v,1.e-10,"spanwise energy");
    closeTo(repeat*x.info.energy.d,y.info.energy.d,1.e-10,"spanwise energy tangent");
    for(int j=0;j<3;j++) {
        auto a=x.force.force[j],b=y.force.force[j];
        closeTo(a.v*repeat,b.v,1.e-9,"spanwise force");
        closeTo(a.d*repeat,b.d,1.e-9,"spanwise force tangent");
        closeTo(x.force.fluidMomentum[j].v*repeat,y.force.fluidMomentum[j].v,1.e-10,"span background");
    }
}
}
int main() try {
    std::cout<<std::setprecision(12)<<std::unitbuf;
    domainChecks();
    parity(8,1);
    parity(8,2);
    parity(12,3);
    parity(12,4);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 1;
}
