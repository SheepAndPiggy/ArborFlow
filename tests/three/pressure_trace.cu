#include <diffibm/three/solver.cuh>
#include "three/forest.cuh"
#include "three/pressure_trace.cuh"
#include "trajectory.cuh"
#include "check.hpp"
#include <array>
#include <iomanip>
#include <numbers>
#include <vector>

using namespace diffibm::three;
using diffibm::Dual;

namespace {
// Recover a quadratic pressure and the derivative of a moving evaluation
// point. A constant additive gauge must pass through exactly once.
__global__ void quadratic(Grid g,Dual* p,Boundary<Dual>* b) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    auto x=g.cells[k/nodes].node(k%nodes);
    p[k]={4+x.x*x.x+.7*x.y-.3*x.z,1.};
    b[k].mu0={.5,.2*x.x};
}
void manufactured() {
    Forest forest({10,3,2});
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    gpu::DeviceArray<Frame> frame(1);
    setFrame({},step.data(),.001,frame.data());
    forest.update(frame.data());
    Topology topology;
    topology.assign(forest.mesh());
    auto g=topology.view();
    gpu::DeviceArray<Dual> pressure(nodes*g.count),support(g.count);
    gpu::DeviceArray<Boundary<Dual>> band(g.count*nodes);
    quadratic<<<blocks(nodes*g.count),threads>>>(g,pressure.data(),band.data());
    gpu::DeviceArray<SolveStats> stats(1);
    stats.fillBytes(0);
    TraceData<Dual> data{g,40,.025,1.,pressure.data(),nullptr,stats.data()};
    std::vector<PressureSite<Dual>> p;
    for(int j=0;j<64;j++) {
        double x=.32+.004*j;
        Tangent feet{Dual(x,1),.53,.48};
        p.push_back({feet,{.6,.8,0.},Dual(1.2*x+.56,1.2)});
    }
    p.push_back({{.5,.5,.5},{0.,0.,0.},0.});
    p.push_back({{.5,.5,.5},{1.,0.,0.},Dual(NAN)});
    p.push_back({{.5,.5,.5},{Dual(1,1),0.,0.},0.});
    p.push_back({{.5,3.,.5},{1.,0.,0.},0.});
    gpu::DeviceArray<PressureSite<Dual>> sites;
    sites.upload(p);
    gpu::DeviceArray<PressureTrace<Dual>> traces(p.size());
    pressureAtSites(data,sites.data(),int(p.size()),traces.data());
    auto result=traces.download();
    double worst=0;
    for(int j=0;j<int(p.size());j++) {
        if(j<64) {
            auto a=result[j];
            double x=p[j].point.x.v;
            require(a.valid==1,"manufactured pressure trace");
            double e=fabs(a.pressure.v-(4+x*x+.7*.53-.3*.48))+fabs(a.pressure.d-(1+2*x));
            require(e<1e-11,"pressure gauge and moving-site derivative");
            worst=std::max(worst,e);
        } else require(!result[j].valid,"invalid pressure site");
    }
    // GLL integrates x^3 exactly on every leaf. The weighted pressure
    // derivative is 1 + (.2/.5) Cov(x,x^2), with Cov(x,x^2)=1/12.
    gpu::DeviceArray<PressureMoment<Dual>> partial;
    gpu::DeviceArray<Dual> reference(1);
    fluidPressureReference(g,band.data(),pressure.data(),partial,reference.data());
    auto mean=reference.download()[0];
    closeTo(mean.v,4.2+1./3,1e-13,"pressure reference");
    closeTo(mean.d,1.+1./30,1e-13,"moving-mask pressure reference");
    data.reference=reference.data();
    pressureAtSites(data,sites.data(),int(p.size()),traces.data());
    auto corrected=traces.download();
    for(int j=0;j<64;j++) {
        closeTo(corrected[j].pressure.v,result[j].pressure.v-mean.v,1e-13,"fluid gauge");
        closeTo(corrected[j].pressure.d,2*p[j].point.x.v-1./30,1e-11,"fluid gauge tangent");
    }
    SolveStats failed{1,1,1,1};
    stats.upload(&failed,1);
    pressureAtSites(data,sites.data(),int(p.size()),traces.data());
    for(auto a:traces.download()) require(!a.valid && !a.pressure.v && !a.pressure.d,"failed solve");
    stats.fillBytes(0);
    support.fillBytes(0);
    data.support=support.data();
    pressureAtSites(data,sites.data(),int(p.size()),traces.data());
    for(auto a:traces.download()) require(!a.valid && !a.pressure.v && !a.pressure.d,"blocked pressure");
    std::cout<<"quadratic_max="<<worst<<'\n';
}

void manualRemap() {
    Options o;
    o.body.heave=o.body.stretch=o.body.spin=0;
    Forest forest(o.grid);
    gpu::DeviceArray<Frame> frame(1);
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    setFrame(o.body,step.data(),o.dt,frame.data());
    forest.update(frame.data());
    Flow flow(o,forest.mesh());
    gpu::DeviceArray<PressureTrace<double>> trace(1);
    gpu::DeviceArray<PressureSite<double>> site;
    PressureSite<double> point{{.5,.5,.5},{1,0,0},-o.body.speed.v/o.dt};
    site.upload(&point,1);
    flow.sampleWallPressure(site.data(),1,trace.data());
    require(trace.download()[0].valid,"startup pressure site");
    auto other=o.body;
    other.origin.x+=.04;
    setFrame(other,step.data(),o.dt,frame.data());
    forest.update(frame.data());
    flow.regrid(forest.mesh());
    require(flow.report().changes==1,"manual remap was not exercised");
    flow.sampleWallPressure(site.data(),1,trace.data());
    require(!trace.download()[0].valid,"auxiliary projection at a site");
    trace.resizeDiscard(flow.grid().count*nodes);
    flow.wallPressure(trace.data());
    for(auto q:trace.download()) require(!q.valid,"auxiliary pressure at wall");
    flow.advance(1);
    flow.wallPressure(trace.data());
    int valid=0;
    for(auto q:trace.download()) valid+=q.valid!=0;
    require(valid>500,"physical projection after remap");
}

using Position=std::array<long double,3>;
Position pose(const Body& b,Position material,long double t) {
    long double phase=sinl(2*std::numbers::pi_v<long double>*b.frequency*t);
    long double a=expl(b.stretch.v*phase),angle=b.spin.v*t;
    auto c=cosl(angle),s=sinl(angle);
    return {b.origin.x+b.speed.v*t+c*a*material[0]-s*material[1]/a,
            b.origin.y+b.heave.v*phase+s*a*material[0]+c*material[1]/a,
            b.origin.z+material[2]};
}
// Independently difference the true material trajectory. The flow is
// inviscid here, so dp/dn=n.(drive - wall acceleration).
double normalGradient(const Options& o,Point foot,Point normal,long double t) {
    const auto& b=o.body;
    auto centre=pose(b,{0,0,0},t);
    long double x=foot.x-centre[0],y=foot.y-centre[1];
    x-=roundl(x); y-=roundl(y);
    auto c=cosl(b.spin.v*t),s=sinl(b.spin.v*t);
    auto a=expl(b.stretch.v*sinl(2*std::numbers::pi_v<long double>*b.frequency*t));
    Position p{(c*x+s*y)/a,(-s*x+c*y)*a,foot.z-centre[2]};
    constexpr long double dt=.00005L;
    auto left=pose(b,p,t-dt),mid=pose(b,p,t),right=pose(b,p,t+dt);
    long double v=0;
    for(int j=0;j<3;j++)
        v+=normal[j]*(o.drive[j].v-(left[j]+right[j]-2*mid[j])/(dt*dt));
    return v;
}

void dynamic() {
    Options o;
    o.grid={6,3,2};
    o.dt=.001;
    o.viscosity=o.wale=0;
    o.body.origin={.996,.477,.513};
    o.body.speed=.48;
    o.body.spin=.7;
    o.body.stretch={.093,1.};
    o.drive={.012,-.017,.019};
    DifferentiableFlow ad(o);
    constexpr double h=1e-6;
    auto other=o;
    other.body.stretch={o.body.stretch.v-h,0};
    Flow lo(other);
    other.body.stretch=o.body.stretch.v+h;
    Flow hi(other);
    gpu::DeviceArray<int> mismatch(1);
    mismatch.fillBytes(0);
    for(int i=0;i<=20;i++) {
        if(i) { ad.advance(1); lo.advance(1); hi.advance(1); }
        auto g=ad.grid();
        compareTopology<<<blocks(g.count),threads>>>(g,lo.grid(),i,mismatch.data());
        compareTopology<<<blocks(g.count),threads>>>(g,hi.grid(),i,mismatch.data());
    }
    require(!mismatch.download()[0],"pressure FD topology");
    auto before=ad.report();
    int count=before.leaves*nodes;
    gpu::DeviceArray<PressureTrace<Dual>> ref(count);
    gpu::DeviceArray<PressureTrace<double>> left(count),right(count);
    ad.wallPressure(ref.data());
    lo.wallPressure(left.data()); hi.wallPressure(right.data());
    auto after=ad.report();
    require(after.finite && !after.pressure.failures && after.pressure.calls==before.pressure.calls &&
            before.energy.v==after.energy.v && after.changes,"pressure observation changed the solver");
    auto values=ref.download();
    auto minus=left.download(),plus=right.download();
    std::vector<Cell> cells(before.leaves);
    std::vector<Boundary<Dual>> b(count);
    gpu::check(cudaMemcpy(cells.data(),ad.grid().cells,cells.size()*sizeof(Cell),cudaMemcpyDeviceToHost),"cells");
    gpu::check(cudaMemcpy(b.data(),ad.boundary(),b.size()*sizeof(b[0]),cudaMemcpyDeviceToHost),"wall data");
    double err=0,norm=0,gradient=0;
    int valid=0;
    for(int k=0;k<count;k++) {
        if(!values[k].valid || !minus[k].valid || !plus[k].valid) continue;
        double fd=(plus[k].pressure-minus[k].pressure)/(2*h);
        norm+=fd*fd;
        err+=std::pow(fd-values[k].pressure.d,2);
        auto foot=cells[k/nodes].node(k%nodes);
        Point n{};
        for(int j=0;j<3;j++) {
            n[j]=b[k].normal[j].v;
            foot[j]-=n[j]*b[k].distance.v;
        }
        gradient=std::max(gradient,fabs(values[k].normalGradient.v-normalGradient(o,foot,n,after.time)));
        ++valid;
    }
    std::cout<<"dynamic steps="<<after.step<<" changes="<<after.changes<<" valid="<<valid
             <<" acceleration_max="<<gradient<<" pressure_fd="<<sqrt(err/norm)<<'\n';
    require(valid>500 && gradient<5.e-7 && sqrt(err/norm)<1.e-4,"unsteady pressure trace");
    gpu::DeviceArray<Dual> action(1);
    Dual spin(.05,.2);
    action.upload(&spin,1);
    ad.advance(1,action.data());
    ref.resizeDiscard(ad.grid().count*nodes);
    ad.wallPressure(ref.data());
    for(auto q:ref.download()) require(!q.valid,"instantaneous action change");
    ad.advance(1,action.data());
    ref.resizeDiscard(ad.grid().count*nodes);
    ad.wallPressure(ref.data());
    valid=0;
    for(auto q:ref.download()) valid+=q.valid!=0;
    require(valid>500,"pressure after constant action");
}
}
int main() try {
    std::cout<<std::unitbuf<<std::setprecision(12);
    manufactured();
    manualRemap();
    dynamic();
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
