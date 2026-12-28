#include "three/surface.cuh"
#include "three/ibm.cuh"
#include <arborflow/three/solver.cuh>
#include "facet_check.cuh"
#include "trajectory.cuh"
#include <algorithm>
#include <iomanip>
#include <vector>
#include <string_view>

using namespace arborflow::three;
using arborflow::Dual;
namespace {
constexpr Point pivot{.475,.49375,.5};
mesh::Geometry plate() {
    mesh::Geometry p;
    p.positions={{.275,.49375,.33},{.675,.49375,.33},{.275,.49375,.67},{.675,.49375,.67}};
    p.triangles={{0,2,1},{1,2,3}};
    return p;
}
template<class T> Load sample(Solver<T>& flow) {
    Load f;
    gpu::check(cudaMemcpy(&f,flow.sampleLoad(),sizeof(f),cudaMemcpyDeviceToHost),"plate force");
    return f;
}
void reject(Options cfg,const mesh::Geometry& p) {
    try { Flow invalid(cfg,p); }
    catch(const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid middle surface accepted");
}
void comoving() {
    Options cfg;
    cfg.body.origin=pivot;
    cfg.dt=.001;
    cfg.body.speed=cfg.background.x=.4;
    cfg.body.stretch=cfg.body.heave=cfg.body.spin=0;
    cfg.viscosity=.0002;
    auto p=plate();
    reject(cfg,p);
    cfg.membrane=true;
    auto bad=p;
    std::swap(bad.triangles.back().v0,bad.triangles.back().v1);
    reject(cfg,bad);
    bad=p;
    bad.triangles.push_back(p.triangles.front());
    reject(cfg,bad);
    bad=p;
    bad.triangles[1]={1,2,0};
    reject(cfg,bad);
    bad=p;
    bad.positions[0]=bad.positions[1];
    reject(cfg,bad);
    auto missing=cfg;
    missing.membraneShift=true;
    missing.wallReconstruction=false;
    reject(missing,p);
    auto wrongLayer=cfg;
    wrongLayer.membraneMoment=true;
    reject(wrongLayer,p);
    auto straining=cfg;
    straining.body.stretch=.05;
    reject(straining,p);
    Flow flow(cfg,p);
    require(!sample(flow).valid,"plate needs a force interval");
    double worst=0;
    for(int i=0;i<8;i++) {
        flow.advance(10);
        auto force=sample(flow);
        require(force.valid && force.fluidVolume.v==1,"zero displaced volume");
        for(int d=0;d<3;d++) worst=std::max(worst,std::abs(force.force[d].v));
    }
    auto r=flow.report();
    require(r.changes>0 && r.finite && !r.pressure.failures && r.fluxDivergence<1e-7,
            "moving uniform sheet");
    std::cout<<"uniform changes="<<r.changes<<" max_force="<<worst<<" slip="<<r.bandSlip<<'\n';
    auto integral=readIntegral(flow);
    require(integral.valid,"co-moving area");
    bool rejected=false;
    try { flow.surfaceLoad(SurfaceRule::Stokes); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"a membrane cannot use the closed-surface rule");
    closeTo(integral.area,.4*.34,1e-13,"moving sheet area");
    for(int i=0;i<3;i++) {
        closeTo(integral.pressureForce[i],0.,1e-10,"co-moving pressure");
        closeTo(integral.viscousForce[i],0.,1e-10,"co-moving traction");
        closeTo(integral.moment[i],0.,1e-10,"co-moving moment");
    }
    require(worst<1e-10 && r.bandSlip<1e-11,"force from a translating mesh");
}

double distance(Point p,const Body& b,double t,double spin) {
    double x=p.x-pivot.x-b.speed.v*t;
    double y=p.y-pivot.y-b.heave.v*sin(2*pi*b.frequency*t);
    double c=cos(spin*t),s=sin(spin*t);
    return std::hypot(std::max(0.,fabs(x*c+y*s)-.2),y*c-x*s,std::max(0.,fabs(p.z-.5)-.17));
}
void moving(bool shift,bool moment=false) {
    Options cfg;
    cfg.membrane=true;
    cfg.body.origin=pivot;
    cfg.body.stretch=0;
    cfg.membraneShift=shift;
    cfg.membraneMoment=moment;
    cfg.body.heave=.015;
    cfg.body.speed=.4;
    cfg.body.spin={.83,1};
    cfg.viscosity=.0000625;
    cfg.background.x=.25;
    cfg.dt=.0006;
    auto p=plate();
    DifferentiableFlow ad(cfg,p);
    constexpr double h=1.e-6;
    cfg.body.spin={.83-h,0};
    Flow lo(cfg,p);
    cfg.body.spin=.83+h;
    Flow hi(cfg,p);
    sample(ad); sample(lo); sample(hi);
    gpu::DeviceArray<int> mismatch(1);
    mismatch.fillBytes(0);
    for(int i=0;i<=80;i++) {
        if(i) { ad.advance(1); lo.advance(1); hi.advance(1); }
        auto g=ad.grid();
        for(auto mesh:{lo.grid(),hi.grid()})
            compareTopology<<<blocks(g.count),threads>>>(g,mesh,i,mismatch.data());
    }
    require(mismatch.download()[0]==0,"sheet FD changed topology");
    auto a=ad.report(),u=lo.report(),v=hi.report();
    for(auto r:{a,u,v})
        require(r.finite && r.mortars && r.changes && !r.pressure.failures && r.fluxDivergence<1e-7,"plate trajectory");
    checkIntegral(readIntegral(ad),readIntegral(lo),readIntegral(hi),h);
    auto f=sample(ad),l=sample(lo),r=sample(hi);
    require(f.valid && l.valid && r.valid,"sheet load interval");
    double num=0,den=0;
    for(int i=0;i<3;i++) {
        double fd=(r.force[i].v-l.force[i].v)/(2*h);
        num+=std::pow(fd-f.force[i].d,2);
        den+=fd*fd;
    }
    double energyError=std::abs((v.energy.v-u.energy.v)/(2*h*a.energy.d)-1);
    std::cout<<"plate changes="<<a.changes<<" energy_relative="<<energyError
             <<" force_relative="<<sqrt(num/den)<<" flux_div="<<a.fluxDivergence<<'\n';
    require(sqrt(num/den)<1.e-4 && energyError<1.e-4,"moving sheet tangent");

    auto g=ad.grid();
    std::vector<Cell> cells(g.count);
    std::vector<Boundary<Dual>> b(g.count*nodes);
    gpu::check(cudaMemcpy(cells.data(),g.cells,g.count*sizeof(Cell),cudaMemcpyDeviceToHost),"plate mesh");
    gpu::check(cudaMemcpy(b.data(),ad.boundary(),b.size()*sizeof(b[0]),cudaMemcpyDeviceToHost),"plate band");
    double eps=.5/32,offset=(.5+sqrt(3.)*.5)/32;
    int inside=0,band=0;
    double err=0;
    for(int k=0;k<int(b.size());k++) {
        auto x=cells[k/nodes].node(k%nodes);
        double d=distance(x,cfg.body,a.time,.83)-offset;
        double z=std::clamp(d/eps,-1.,1.);
        closeTo(b[k].mu0.v,.5*(1+z+sin(pi*z)/pi),1e-11,"two-sided mask");
        if(d<=-eps) ++inside;
        if(std::abs(d)>=eps) continue;
        ++band;
        auto fd=(distance(x,cfg.body,a.time,.83+h)-distance(x,cfg.body,a.time,.83-h))/(2*h);
        err=std::max(err,std::abs(b[k].distance.d-fd));
        closeTo(b[k].distance.v,d,1e-12,"distance to moving sheet");
    }
    std::cout<<"solid_nodes="<<inside<<" band="<<band<<" distance_tangent_max="<<err<<'\n';
    require(inside && band && err<1e-8,"sheet coverage or tangent");
}
__global__ void coverage(int count,double eps,const Boundary<double>* b,
                         const WallSample<double>* s,int* sums) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=count || b[k].distance<0 || b[k].distance>=eps) return;
    atomicAdd(sums,1);
    if(!s[k].valid) atomicAdd(sums+1,1);
}

// Count actual ghost stencils on the moving physical trajectory.
// This is separate from the frozen zero-velocity support scan.
__global__ void checkBand(Grid g,double eps,const Boundary<double>* b,const WallSample<double>* shear,
                          const PressureTrace<double>* pressure,unsigned long long* counts) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    if(b[k].distance<2*eps && g.cells[k/nodes].h>3*eps) atomicAdd(counts+2,1ull);
    if(b[k].distance<0 || b[k].distance>=eps) return;
    atomicAdd(counts,1ull);
    if(!shear[k].valid || !pressure[k].valid) atomicAdd(counts+1,1ull);
}
void wallBand(int steps) {
    Options o;
    o.grid={8,4,2};
    o.dt=.0004;
    o.viscosity=.0000625;
    o.background.x=.25;
    o.body.origin=pivot;
    o.body.speed=.12;
    o.body.heave=.015;
    o.body.stretch=0;
    o.body.spin=.83;
    o.membrane=o.membraneShift=o.membraneMoment=o.wallBand=true;
    o.probeGap=1;
    Flow solver(o,plate());
    gpu::DeviceArray<unsigned long long> counts(3);
    counts.fillBytes(0);
    gpu::DeviceArray<WallSample<double>> shear;
    gpu::DeviceArray<PressureTrace<double>> pressure;
    for(int i=0;i<=steps;i+=25) {
        if(i) solver.advance(25);
        auto g=solver.grid();
        shear.resizeDiscard(g.count*nodes);
        pressure.resizeDiscard(g.count*nodes);
        solver.wallShear(shear.data());
        solver.wallPressure(pressure.data());
        checkBand<<<blocks(g.count*nodes),threads>>>(g,.5/64,solver.boundary(),shear.data(),
                                                       pressure.data(),counts.data());
    }
    auto a=counts.download();
    auto r=solver.report();
    std::cout<<"steps="<<r.step<<" changes="<<r.changes<<" leaves="<<r.leaves
             <<" samples="<<a[0]<<" missing="<<a[1]<<" coarse="<<a[2]<<'\n';
    require(r.step==steps && r.changes && r.finite && !r.pressure.failures &&
            r.fluxDivergence<1.e-7,"moving wall band trajectory");
    require(a[0]>0 && a[1]==0 && a[2]==0,"inadequate physical wall band");
}

// Only support availability is being measured here. It depends on the
// moving mesh and SDF, not on the particular velocity in an active leaf.
void probeStudy() {
    for(unsigned layers:{2,3,4,5}) {
        Options o;
        o.grid={8,4,layers};
        o.membrane=true;
        o.body.stretch=0;
        o.body.origin=pivot;
        o.body.speed=.12;
        o.body.heave=.015;
        o.body.spin=.83;
        MovingSurface surface(o,plate());
        Topology topology;
        gpu::DeviceArray<Frame> frame(1);
        gpu::DeviceArray<int> step(1),sums(2);
        gpu::DeviceArray<Boundary<double>> b;
        gpu::DeviceArray<Point> u;
        gpu::DeviceArray<double> support;
        gpu::DeviceArray<WallSample<double>> stress;
        for(int i=0;i<=625;i+=25) {
            step.upload(&i,1);
            setFrame(o.body,step.data(),.0004,frame.data());
            surface.pose(frame.data(),true);
            topology.assign(surface.mesh(),true,4);
            auto g=topology.view();
            int count=g.count*nodes;
            double eps=.5/64;
            b.resizeDiscard(count);
            u.resizeDiscard(count);
            support.resizeDiscard(g.count);
            stress.resizeDiscard(count);
            u.fillBytes(0);
            surface.measure(g,frame.data(),eps,b.data());
            fluidSupport(g,eps,b.data(),support.data());
            for(double gap:{1.,2.,2.5}) {
                shear(g,eps,64,b.data(),support.data(),u.data(),1.,stress.data(),gap);
                sums.fillBytes(0);
                coverage<<<blocks(count),threads>>>(count,eps,b.data(),stress.data(),sums.data());
                auto a=sums.download();
                std::cout<<"layers="<<layers<<" gap="<<gap<<" step="<<i<<" leaves="<<g.count
                         <<" samples="<<a[0]<<" missing="<<a[1]<<'\n';
                require(a[0]>0 && (layers!=3 || gap!=2.5 || !a[1]),"plate probe support");
            }
        }
    }
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(12);
    if(argc==2 && std::string_view(argv[1])=="--band") {
        wallBand(625);
        return 0;
    }
    if(argc!=1) {
        require(argc==2 && std::string_view(argv[1])=="--coverage","usage: test_3d_membrane [--coverage|--band]");
        probeStudy();
        return 0;
    }
    comoving();
    moving(false);
    moving(true);
    moving(true,true);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
