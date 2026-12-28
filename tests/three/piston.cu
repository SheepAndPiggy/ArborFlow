#include <arborflow/three/solver.cuh>
#include "three/forest.cuh"
#include "check.hpp"
#include <iomanip>
#include <iostream>
#include <string>
#include <algorithm>

using namespace arborflow::three;
namespace {
template<int X,int Z,bool membrane>
__global__ void piston(Grid g,double eps,const Frame* body,Boundary<double>* b) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*g.count) return;
    double scale=1/sqrt(double(1+X*X+Z*Z));
    auto x=g.cells[k/nodes].node(k%nodes);
    Point normal{X*scale,scale,Z*scale};
    double y=X*x.x+x.y+Z*x.z-body->center.y.v;
    y-=nearbyint(y);
    Boundary<double> a{};
    a.normal=normal;
    a.wall=normal;
    if constexpr(membrane) b[k]=membraneMoments(a,y*scale,eps);
    else {
        if(y<0) a.normal=-normal;
        b[k]=moments(a,fabs(y)*scale-body->axes.y.v,eps);
    }
}
template<int X,int Z,bool membrane>
void boundary(Grid g,const Frame* body,double eps,const int*,double,Boundary<double>* b) {
    piston<X,Z,membrane><<<blocks(nodes*g.count),threads>>>(g,eps,body,b);
}
struct Errors {
    double mean,fluid,flux,outer,volume,core,minMu,normal;
};
__global__ void check(Grid g,Point exact,const Point* u,const Point* m,const Boundary<double>* b,Errors* out) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    Errors a{};
    a.minMu=1;
    double h=g.cells[c].h;
    for(int j=0;j<nodes;j++) {
        int k=nodes*c+j;
        double w=mass(j)*h*h*h;
        auto e=m[k]-exact;
        a.mean+=w*dot(m[k],exact);
        a.normal=fmax(a.normal,fabs(dot(e,exact)));
        a.flux=fmax(a.flux,sqrt(dot(e,e)));
        a.minMu=fmin(a.minMu,b[k].mu0);
        if(b[k].mu0==0) a.core+=w;
        if(b[k].mu0==1) {
            auto d=u[k]-exact;
            a.outer=fmax(a.outer,sqrt(dot(d,d)));
            a.fluid+=w*dot(u[k],exact);
            a.volume+=w;
        }
    }
    out[c]=a;
}
// For a unit normal impulse, the exterior pressure impulse has slope
// -1. Its drop along the entire connected fluid column equals its length.
struct Jump {
    double sum[2],count[2],total,grad;
};
__global__ void pressureJump(Grid g,Point normal,const Boundary<double>* b,
                             const PressureTrace<double>* p,double dt,double eps,Jump* out) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    Jump a{};
    for(int j=0;j<nodes;j++) {
        int k=c*nodes+j;
        if(b[k].distance<0 || b[k].distance>=eps) continue;
        ++a.total;
        if(!p[k].valid) continue;
        int forward=dot(normal,b[k].normal)>0;
        ++a.count[forward];
        a.sum[forward]+=p[k].pressure*dt;
        a.grad=fmax(a.grad,fabs(p[k].normalGradient*dt+(forward ? 1 : -1)));
    }
    out[c]=a;
}
double checkPressure(Flow& solver,Point normal,double dt,double eps,double spacing,bool shift) {
    auto g=solver.grid();
    gpu::DeviceArray<PressureTrace<double>> p(g.count*nodes);
    gpu::DeviceArray<Jump> rows(g.count);
    solver.wallPressure(p.data());
    pressureJump<<<blocks(g.count),threads>>>(g,normal,solver.boundary(),p.data(),dt,eps,rows.data());
    Jump a{};
    for(auto row:rows.download()) {
        for(int j=0;j<2;j++) {
            a.count[j]+=row.count[j];
            a.sum[j]+=row.sum[j];
        }
        a.total+=row.total;
        a.grad=std::max(a.grad,row.grad);
    }
    require(a.count[0] && a.count[1] && a.count[0]+a.count[1]==a.total &&
            a.grad<1.e-12,"piston Neumann data");
    double jump=a.sum[1]/a.count[1]-a.sum[0]/a.count[0];
    double expected=shift ? spacing : spacing-2*membraneOffset(eps);
    double err=fabs(jump/expected-1);
    std::cout<<" jump_relative="<<err<<" fraction="<<(a.count[0]+a.count[1])/a.total;
    return err;
}

// The exact velocity everywhere after the impulsive start is the unit
// normal. Use the same geometric refinement for the two pressure tests.
template<int X,int Z,bool membrane>
Errors trial(int roots,double phase,bool shift=false,bool moment=false) {
    constexpr double width=.5;
    Options cfg;
    cfg.grid={roots,3,2};
    double h=1./(roots*4);
    cfg.membrane=membrane;
    cfg.membraneShift=shift;
    cfg.membraneMoment=moment;
    cfg.probeGap=2.5;
    cfg.viscosity=cfg.wale=0;
    cfg.body.stretch=cfg.body.heave=cfg.body.spin=0;
    cfg.body.origin.y=.5+phase*h;
    cfg.body.radius=.5*width*h;
    // Periodic copies of X*x+y+Z*z=intercept. The mesh generator
    // clips the input patches to the unit box on its device tree.
    mesh::Geometry plates;
    double length=sqrt(1.+X*X+Z*Z);
    for(int i=0;i<=X+Z;i++) for(double dir:{1.,-1.}) {
        double intercept=cfg.body.origin.y+i+dir*.5*width*h*length;
        unsigned v=plates.positions.size();
        for(int j=0;j<4;j++) {
            double x=j%2,z=j/2;
            plates.positions.push_back({x,intercept-X*x-Z*z,z});
        }
        plates.triangles.push_back({v,v+1,v+2});
        plates.triangles.push_back({v+1,v+3,v+2});
    }
    surface::SurfaceData surface;
    surface.build(plates,{},false);
    Forest tree(cfg.grid);
    tree.update(surface.view());
    Flow solver(cfg,tree.mesh(),nullptr,boundary<X,Z,membrane>);
    auto r=solver.report();
    if(!r.finite || r.pressure.failures || r.fluxDivergence>=1e-7 || !r.mortars)
        throw std::runtime_error("invalid piston projection");
    auto g=solver.grid();
    gpu::DeviceArray<Errors> partial(g.count);
    check<<<blocks(g.count),threads>>>(g,Point{X/length,1/length,Z/length},solver.projected(),
                                      solver.transportFlux(),solver.boundary(),partial.data());
    Errors a{};
    a.minMu=1;
    for(auto b:partial.download()) {
        a.mean+=b.mean; a.fluid+=b.fluid; a.volume+=b.volume;
        a.normal=std::max(a.normal,b.normal);
        a.flux=std::max(a.flux,b.flux); a.outer=std::max(a.outer,b.outer);
        a.core+=b.core; a.minMu=std::min(a.minMu,b.minMu);
    }
    require(a.volume>0,"no exterior fluid in piston test");
    std::cout<<"sigma="<<membrane<<" plane="<<X<<1<<Z<<" n="<<4*roots<<" width="<<width<<" phase="<<phase<<" eps="<<cfg.kernelCells()
             <<" shift="<<shift<<" moment="<<moment<<" half="<<(membrane ? membraneOffset(.5) : width/2)<<" leaves="<<g.count<<" minMu="<<a.minMu
             <<" normal="<<a.normal<<" core="<<a.core/h/length<<" mean="<<a.mean<<" flux_error="<<a.flux
             <<" exterior="<<a.fluid/a.volume<<" exterior_max="<<a.outer
             <<" weak="<<r.weakDivergence<<" it="<<r.pressure.iterations;
    double pressure=membrane ? checkPressure(solver,{X/length,1/length,Z/length},cfg.dt,.5*h,1/length,shift) : 0.;
    std::cout<<'\n';
    if(membrane) {
        require(pressure<.001*h*h,"pressure impulse jump");
        double tolerance=.0025*h*h;
        require(a.core>0 && a.flux<tolerance && a.outer<tolerance,"membrane velocity mismatch");
    }
    return a;
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(11);
    int roots=argc>1 ? std::stoi(argv[1]) : 8;
    bool moment=argc==3 && std::string(argv[2])=="--moment";
    bool shift=moment || (argc==3 && std::string(argv[2])=="--shift");
    require((argc<=2 || shift) && roots>=8 && roots<=32,"usage: test_3d_piston [roots 8..32] [--shift|--moment]");
    auto thin=trial<0,0,false>(roots,.25);
    require(thin.flux>.1,"insensitive thin-wall control");
    for(double phase:{0.,.125,.25,.375,.5}) {
        trial<0,0,true>(roots,phase,shift,moment);
        trial<1,0,true>(roots,phase,shift,moment);
        trial<1,1,true>(roots,phase,shift,moment);
        trial<2,0,true>(roots,phase,shift,moment);
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
