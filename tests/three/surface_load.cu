#include "three/surface_load.cuh"
#include "facet_check.cuh"
#include "sphere.hpp"
#include <array>
#include <iomanip>

using namespace arborflow::three;
using arborflow::Dual;
namespace {
constexpr Point pivot{.45,.4,.5};
constexpr double nu=.01;

__global__ void analytic(Grid g,Tangent* u,Dual* p) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.count*nodes) return;
    auto x=g.cells[i/nodes].node(i%nodes);
    double d=x.y-pivot.y;
    u[i]={(2+x.z)*d,0,(1.-x.x)*d};
    p[i]={2+3*x.x-x.z+.3*d,.17};
}

using Values=std::array<long double,10>;
// An independent degree-two rule uses the three edge midpoints.
// The facet moves in x and both viscosity and pressure change with t.
Values exact(long double t) {
    long double width=.5L+.14L*t,area=width*.4L/2;
    Values result{};
    for(auto b:{std::pair{.5L,0.L},std::pair{0.L,.5L},std::pair{.5L,.5L}}) {
        long double x=.25L+b.first*width,z=.3L+b.second*.4L;
        long double p=2+3*x-z+.17L*t,mu=nu+.003L*t;
        long double tx=mu*(2+z),tz=mu*(1-x);
        Values node{0,-p,0,tx,0,tz,(z-pivot.z)*p,(z-pivot.z)*tx-(x-pivot.x)*tz,
                    -(x-pivot.x)*p,1};
        for(size_t j=0;j<node.size();j++) result[j]+=area*node[j]/3;
    }
    return result;
}

SurfaceLoad<Dual> read(SurfaceView<Dual> result) {
    SurfaceLoad<Dual> a;
    gpu::check(cudaMemcpy(&a,result.total,sizeof(a),cudaMemcpyDeviceToHost),"surface integral");
    return a;
}

void manufactured() {
    Options o;
    o.grid={8,3,2};
    o.body.origin=pivot;
    o.body.heave=o.body.speed=o.body.spin=o.body.stretch=0;
    gpu::DeviceArray<Frame> frame(1);
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    setFrame(o.body,step.data(),o.dt,frame.data());
    Forest forest(o.grid);
    forest.update(frame.data());
    Topology topology;
    topology.assign(forest.mesh());
    auto g=topology.view();
    gpu::DeviceArray<Tangent> u(g.count*nodes);
    gpu::DeviceArray<Dual> p(g.count*nodes),support(g.count);
    analytic<<<blocks(g.count*nodes),threads>>>(g,u.data(),p.data());
    gpu::DeviceArray<SolveStats> stats(1);
    stats.fillBytes(0);
    TraceData<Dual> data{g,32,1./32,1.,p.data(),nullptr,stats.data()};
    TraceMotion motion{frame.data(),{},o.background,{0,.3,0},Dual(nu,.003),o.dt,
                       false,true,false,false,false};

    mesh::Triangle face{0,1,2};
    mesh::Vec3d points[]={{.25,.4,.3},{.25,.4,.7},{.75,.4,.3}};
    Tangent posed[]={{.25,.4,.3},{.25,.4,.7},{Dual(.75,.14),.4,.3}};
    gpu::DeviceArray<mesh::Triangle> f;
    gpu::DeviceArray<mesh::Vec3d> ref;
    gpu::DeviceArray<Tangent> vertices;
    f.upload(&face,1);
    ref.upload(points,3);
    vertices.upload(posed,3);
    FacetMesh mesh{1,f.data(),ref.data(),vertices.data(),false};
    SurfaceQuadrature<Dual> rule;
    auto a=read(rule.sample(mesh,data,u.data(),motion));
    require(a.valid && a.coverage==1.,"incomplete surface quadrature");
    Dual values[]={a.pressureForce.x,a.pressureForce.y,a.pressureForce.z,
                   a.viscousForce.x,a.viscousForce.y,a.viscousForce.z,
                   a.moment.x,a.moment.y,a.moment.z,a.area};
    constexpr long double dt=1e-6L;
    auto base=exact(0),lo=exact(-dt),hi=exact(dt);
    double error=0,derivative=0;
    for(int i=0;i<10;i++) {
        error=std::max(error,std::abs(values[i].v-double(base[i])));
        derivative=std::max(derivative,std::abs(values[i].d-double((hi[i]-lo[i])/(2*dt))));
    }
    std::cout<<"surface manufactured area="<<a.area.v<<" pressure_y="<<a.pressureForce.y.v
             <<" max="<<error<<" tangent_max="<<derivative<<'\n';
    require(error<1.e-11 && derivative<1.e-10,"manufactured stress integral");
    SurfaceSite sites[]={{0,.2,.3,1},{0,.2,.3,-1},{1,.2,.3,1},{-.5,.2,.3,1},
                         {0,.8,.3,1},{0,-.2,.3,1},{0,.2,.3,0},{0,.2,NAN,1}};
    gpu::DeviceArray<SurfaceSite> query;
    query.upload(sites,8);
    gpu::DeviceArray<SurfaceSample<Dual>> samples(8);
    Dual mean{1.12,.19};
    gpu::DeviceArray<Dual> gauge;
    gauge.upload(&mean,1);
    data.reference=gauge.data();
    // Nonuniform material displacement, a moving pressure gauge, and
    // viscosity variation all contribute to the observed derivative.
    rule.observe(mesh,data,u.data(),motion,query.data(),8,samples.data());
    auto single=samples.download();
    for(int i=0;i<8;i++) {
        auto a=single[i];
        require(a.valid.v==(i==0) && a.shearValid.v==a.valid.v,"invalid surface address accepted");
        if(i) require(a.pressure.v==0 && a.pressure.d==0 && a.shear.x.v==0,
                      "invalid material observation leaked data");
    }
    auto sample=single.front();
    closeTo(sample.point.x.v,.40,1e-14,"material x");
    closeTo(sample.point.z.v,.38,1e-14,"material z");
    closeTo(sample.point.x.d,.042,1e-14,"material derivative");
    closeTo(sample.normal.y.v,1.,1e-14,"material normal");
    closeTo(sample.pressure.v,2.+3*.4-.38-mean.v,1e-12,"material pressure");
    closeTo(sample.pressure.d,.17+3*.042-mean.d,1e-11,"material pressure derivative");
    closeTo(sample.pressureMean.d,mean.d,1e-14,"material reference");
    closeTo(sample.shear.x.v,nu*2.38,1e-12,"material shear x");
    closeTo(sample.shear.y.v,0.,1e-12,"material shear y");
    closeTo(sample.shear.z.d,.003*.60-.042*nu,1e-12,"material shear derivative");
    // A sheet samples both displaced sides. Equal shear rates cancel,
    // while the pressure difference comes only from the given slope.
    mesh.membrane=true;
    data.epsilon=.5/32;
    a=read(rule.sample(mesh,data,u.data(),motion));
    require(a.valid,"incomplete membrane");
    closeTo(a.pressureForce.y.v,-.1*.6*membraneOffset(data.epsilon),1.e-12,"membrane pressure jump");
    // The tangential field is referenced to the midplane. Its odd
    // symmetry still gives equal and opposite tractions.
    closeTo(a.viscousForce.x.v,0.,1.e-12,"membrane viscous balance");
    closeTo(a.viscousForce.z.v,0.,1.e-12,"membrane viscous balance");
    data.shift=membraneOffset(data.epsilon);
    rule.observe(mesh,data,u.data(),motion,query.data(),2,samples.data());
    auto sheet=samples.download();
    for(int side=0;side<2;side++) {
        auto x=sheet[side];
        double sign=side ? -1. : 1.;
        require(x.valid.v && x.shearValid.v,"one membrane side lost");
        closeTo(x.pressure.v,sample.pressure.v,1e-12,"pressure on midplane");
        closeTo(x.shear.x.v,sign*sample.shear.x.v,1e-12,"shear sign");
        closeTo(x.shear.z.d,sign*sample.shear.z.d,1e-11,"side derivative");
    }
    support.fillBytes(0);
    data.support=support.data();
    a=read(rule.sample(mesh,data,u.data(),motion));
    require(!a.valid && a.coverage==0 && !a.pressureForce.y.v,"blocked surface must be invalid");
}

// Compare the pressure integral on an actual piecewise planar surface
// with the separately measured fluid momentum, and the dilute model.
void startup(int roots,int rings,unsigned layers) {
    require(roots>=8 && roots<=32 && rings>=8 && rings<=192 && layers>=1 && layers<=8,"sphere parameters");
    Options o;
    o.grid={roots,3,layers};
    o.body.origin={.387345,.5037035,.4913585};
    o.body.speed={1.,1.};
    o.body.heave=o.body.spin=o.body.stretch=0;
    double radius=.125;
    auto mesh=sphere(o.body.origin,radius,rings);
    DifferentiableFlow solver(o,mesh);
    bool rejected=false;
    try { solver.surfaceLoad(SurfaceRule::Stokes); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"a pressure impulse is not steady creeping flow");
    auto a=readIntegral(solver);
    Load l;
    gpu::check(cudaMemcpy(&l,solver.sampleLoad(),sizeof(l),cudaMemcpyDeviceToHost),"sphere momentum");
    auto report=solver.report();
    double c=4*pi*radius*radius*radius/3;
    double theta=(1-c)/(2+c),measured=-a.pressureForce.x.v*o.dt/c;
    double error=fabs(measured/theta-1);
    double momentum=l.fluidMomentum.x.v/c;
    double consistency=fabs(measured/momentum-1);
    double tangent=fabs(a.pressureForce.x.d/a.pressureForce.x.v-1);
    double cross=hypot(a.pressureForce.y.v,a.pressureForce.z.v)*o.dt/c;
    std::cout<<"sphere n="<<4*roots<<" rings="<<rings<<" layers="<<layers
             <<" leaves="<<report.leaves<<" area="<<a.area.v<<" volume="<<1-l.fluidVolume.v
             <<" reference="<<theta<<" momentum="<<momentum<<" traction="<<measured
             <<" relative="<<error<<" balance="<<consistency<<" speed_tangent_error="<<tangent
             <<" transverse="<<cross<<'\n';
    require(a.valid && !l.valid && report.finite && !report.pressure.failures &&
            tangent<1.e-7 && cross<.01,"sphere traction coverage or symmetry");
    if(rings>=48 && roots==32 && layers>=6)
        require(error<.01 && consistency<.01,"sphere pressure impulse");
    else if(rings>=32) require(error<.08 && consistency<.08,"coarse sphere pressure impulse");
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(12);
    if(argc==4) startup(std::stoi(argv[1]),std::stoi(argv[2]),std::stoul(argv[3]));
    else if(argc==1) {
        manufactured();
        startup(8,32,2);
    } else throw std::invalid_argument("usage: test_3d_surface_load [roots rings layers]");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
