#include "three/surface_load.cuh"
#include "three/ibm.cuh"
#include "sphere.hpp"
#include "facet_check.cuh"
#include <iomanip>

using namespace arborflow::three;
using arborflow::Dual;
namespace {
constexpr double radius=.125;
constexpr Point centre{.387345,.5037035,.4913585};

// Independent creeping-flow solution in an unbounded medium. Only the
// probe stencils near the sphere are used, no periodic PDE is advanced.
__global__ void stokes(Grid g,Dual a,Tangent* u,Dual* p) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    auto x=g.cells[k/nodes].node(k%nodes)-centre;
    double r=fmax(sqrt(dot(x,x)),radius);
    auto q=a/r;
    Dual t=1-.75*q-.25*q*q*q;
    u[k]=Tangent{t,0,0}+Tangent{x.x,x.y,x.z}*(.75*q*(q*q-1.)*x.x/(r*r));
    p[k]=-1.5*a*x.x/(r*r*r);
}
__global__ void dilate(FacetMesh mesh,Dual a,Tangent* posed) {
    unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=mesh.vertexCount) return;
    auto p=mesh.reference[k];
    Tangent origin{centre.x,centre.y,centre.z};
    posed[k]=origin+(Tangent{p.x,p.y,p.z}-origin)*(a/radius);
}

void check(int roots,int rings,unsigned layers) {
    require(roots>=8 && roots<=32 && rings>=16 && rings<=192 && layers>=1 && layers<=8,
            "sphere parameters");
    Options o;
    o.body.origin=centre;
    o.grid={roots,3,layers};
    o.body.heave=o.body.stretch=o.body.spin=o.body.speed=0;
    o.viscosity=1;
    MovingSurface body(o,sphere(centre,radius,rings));
    gpu::DeviceArray<Frame> frame(1);
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    setFrame(o.body,step.data(),o.dt,frame.data());
    body.pose(frame.data(),true);
    Topology topology;
    topology.assign(body.mesh(),true);
    auto g=topology.view();
    gpu::DeviceArray<Boundary<Dual>> b(g.count*nodes);
    int n=roots*4;
    body.measure(g,frame.data(),1./n,b.data());
    gpu::DeviceArray<Tangent> u(g.count*nodes),posed(body.vertexCount());
    gpu::DeviceArray<Dual> p(g.count*nodes),support(g.count);
    fluidSupport(g,1./n,b.data(),support.data());
    gpu::DeviceArray<SolveStats> stats(1);
    stats.fillBytes(0);
    TraceData<Dual> data{g,n,1./n,1.,p.data(),support.data(),stats.data()};
    TraceMotion motion{frame.data(),{},o.background,o.drive,o.viscosity,o.dt,false,true,false,false,false};
    SurfaceQuadrature<Dual> integration;
    auto mesh=body.facets();
    mesh.vertices=posed.data();
    // Freeze the octree and fluid support. Move every vertex, quadrature
    // point, and the analytic flow to test the curvature derivative itself.
    auto sample=[&](Dual a,SurfaceRule rule) {
        dilate<<<blocks(int(mesh.vertexCount)),threads>>>(mesh,a,posed.data());
        stokes<<<blocks(g.count*nodes),threads>>>(g,a,u.data(),p.data());
        SurfaceLoad<Dual> y;
        auto result=integration.sample(mesh,data,u.data(),motion,rule);
        gpu::check(cudaMemcpy(&y,result.total,sizeof(y),cudaMemcpyDeviceToHost),"Stokes traction");
        require(y.valid,"incomplete Stokes wall");
        return y;
    };
    auto ad=sample({radius,1},SurfaceRule::Stokes);
    auto flat=sample({radius,1},SurfaceRule::Distance);
    double h=1e-6;
    auto lo=sample(radius-h,SurfaceRule::Stokes),hi=sample(radius+h,SurfaceRule::Stokes);
    double fp=ad.pressureForce.x.v/(2*pi*radius),fv=ad.viscousForce.x.v/(4*pi*radius);
    double pfd=(hi.pressureForce.x.v-lo.pressureForce.x.v)/(2*h);
    double vfd=(hi.viscousForce.x.v-lo.viscousForce.x.v)/(2*h);
    double ep=std::abs(ad.pressureForce.x.d/pfd-1),ev=std::abs(ad.viscousForce.x.d/vfd-1);
    std::cout<<"n="<<n<<" rings="<<rings<<" layers="<<layers<<" leaves="<<g.count
             <<" p_distance="<<flat.pressureForce.x.v/(2*pi*radius)
             <<" v_distance="<<flat.viscousForce.x.v/(4*pi*radius)
             <<" p_radial="<<fp<<" v_radial="<<fv<<" total="<<(fp+2*fv)/3
             <<" p_tangent="<<ep<<" v_tangent="<<ev<<'\n';
    require(ep<1.e-5 && ev<1.e-5,"Stokes curvature or probe tangent");
    if(rings>=64) require(std::abs(fp-1)<.01 && std::abs(fv-1)<.02,"smooth sphere surface stress");
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(12);
    if(argc==4) check(std::stoi(argv[1]),std::stoi(argv[2]),std::stoul(argv[3]));
    else if(argc==1) check(8,64,2);
    else throw std::invalid_argument("usage: test_3d_stokes [roots rings layers]");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
