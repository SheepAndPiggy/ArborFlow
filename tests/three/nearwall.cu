#include "three/forest.cuh"
#include "three/channel.cuh"
#include <diffibm/three/solver.cuh>
#include "check.hpp"
#include <algorithm>
#include <iomanip>

using namespace diffibm::three;
namespace {
constexpr double ri=.2, ro=.4;
constexpr double C=1./(1./(ri*ri)-1./(ro*ro));

// Input triangulations for the generator only. The verification uses
// analytic distances and independently evaluated exact profiles.
mesh::Geometry surfaceMesh(bool curved,double shift=0) {
    if(!curved) return channelPlates(shift);
    mesh::Geometry shape;
    constexpr int pieces=192;
    for(int j=0;j<2;j++) for(int i=0;i<pieces;i++) {
        double r=j ? ro : ri;
        auto a=unsigned(shape.positions.size());
        for(int q=0;q<4;q++) {
            double f=double(i+q%2)/pieces;
            shape.positions.push_back({.5+r*cos(2*pi*f),.5+r*sin(2*pi*f),double(q/2)});
        }
        shape.triangles.push_back({a,a+1,a+2});
        shape.triangles.push_back({a+1,a+3,a+2});
    }
    return shape;
}

template<bool curved>
__global__ void profile(Grid g,double eps,double speed, const Frame* frame,
                        const int* step,double dt,Point* initial,Boundary<double>* band) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*g.count) return;
    auto p=g.cells[k/27].node(k%27);
    Boundary<double> b{};
    double d;
    if constexpr(curved) {
        double x=p.x-.5,y=p.y-.5,r=hypot(x,y);
        if(initial) {
            double omega=r<ri/2 ? 1 : C*(1/(r*r)-1/(ro*ro));
            initial[k]={-omega*y,omega*x,0};
            return;
        }
        bool rotor=r<(ri+ro)/2;
        d=rotor ? r-ri : ro-r;
        if(r>0) b.normal=Point{x,y,0}*((rotor ? 1. : -1.)/r);
        if(rotor) {
            b.wall={-y,x,0};
            b.gradient={-b.normal.y,b.normal.x,0};
        }
    } else {
        if(!initial) speed=frame->velocity.x.v;
        double y=p.y-.25-(initial ? 0. : speed*(*step)*dt+(frame->center.y.v-.5));
        y-=floor(y);
        if(initial) {
            initial[k]={sin(2*pi*y),speed,0};
            return;
        }
        bool lower=y<.25 || y>=.75;
        d=lower ? (y>=.75 ? y-1 : y) : .5-y;
        b.normal={0,lower ? 1. : -1.,0};
        b.wall={0,speed,0};
    }
    band[k]=moments(b,d,eps);
}

template<bool curved>
void initial(Grid g,const Options& o,Point* u) {
    profile<curved><<<blocks(nodes*g.count),threads>>>(g,0,o.body.speed.v,nullptr,nullptr,0,u,nullptr);
}
template<bool curved>
void measureWall(Grid g,const Frame* frame,double eps,const int* step,double dt,Boundary<double>* b) {
    profile<curved><<<blocks(nodes*g.count),threads>>>(g,eps,0,frame,step,dt,nullptr,b);
}

__global__ void parabola(Grid g,double center,Point* initial) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*g.count) return;
    double y=4*(g.cells[k/nodes].node(k%nodes).y-center);
    initial[k]={1-y*y,0,0};
}
void poiseuille(Grid g,const Options& o,Point* u) {
    parabola<<<blocks(nodes*g.count),threads>>>(g,o.body.origin.y,u);
}
void forceStudy(int roots,int level,int steps,double offset=0) {
    require(roots>=2 && roots<=256 && level>=1 && level<=12 && steps>0 &&
            offset>=0 && offset<1,"invalid channel study");
    Options o;
    o.grid={roots,level,2};
    o.body.speed=0;
    o.body.heave=0;
    double shift=offset/(roots<<(level-1));
    o.body.origin.y=.5+shift;
    o.stationaryBoundary=true;
    o.dt=.00025;
    o.viscosity=.002;
    o.drive.x=32*o.viscosity.v;
    Forest forest(o.grid);
    surface::SurfaceData surface;
    surface.build(surfaceMesh(false,shift),{},false);
    forest.update(surface.view());
    Flow flow(o,forest.mesh(),poiseuille,measureWall<false>);
    // Exclude the transient of the initial smoothed profile from the
    // steady drag measurement. Sample again after an equal time interval.
    flow.advance(steps);
    flow.sampleLoad();
    flow.advance(steps);
    Load l;
    gpu::check(cudaMemcpy(&l,flow.sampleLoad(),sizeof(l),cudaMemcpyDeviceToHost),"channel load");
    auto r=flow.report();
    double exact=16*o.viscosity.v;
    double rel=std::abs(l.force.x.v/exact-1);
    std::cout<<"Poiseuille n="<<(roots<<(level-1))<<" offset="<<offset<<" leaves="<<r.leaves<<" t="<<r.time
             <<" force="<<l.force.x.v<<" exact="<<exact<<" rel="<<rel
             <<" Py="<<l.fluidMomentum.y.v<<" mean="<<l.fluidMomentum.x.v/l.fluidVolume.v
             <<" volume="<<l.fluidVolume.v<<" weak="<<r.weakDivergence<<'\n';
    require(l.valid && l.interval==steps*o.dt && r.finite && !r.pressure.failures &&
            r.mortars && r.maxEddy<1e-14,"driven channel");
    closeTo(l.fluidVolume.v,.5,1e-12,"channel volume");
    closeTo(std::abs(l.force.y.v)+std::abs(l.force.z.v),0,1e-10,"channel transverse force");
    require(rel<1e-4,"channel drag");
}

struct Error {
    double sum,area,near,strip,shear,samples,total,peak,err[2],used[2];
};
template<bool curved>
__global__ void error(Grid g,double eps,double speed,double nu,double time,
                      const Point* u,const WallSample<double>* s,Error* out) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    auto cell=g.cells[c];
    Error a{};
    for(int j=0;j<27;j++) {
        int k=c*27+j;
        auto p=cell.node(j);
        double d;
        Point exact{},tau{};
        int side;
        if constexpr(curved) {
            double x=p.x-.5,y=p.y-.5,r=hypot(x,y);
            d=fmin(r-ri,ro-r);
            if(d<0) continue;
            double omega=C*(1/(r*r)-1/(ro*ro));
            exact={-omega*y,omega*x,0};
            side=r<(ri+ro)/2 ? 0 : 1;
            double radius=side ? ro : ri;
            // Normal into fluid is +e_r at the rotor and -e_r at the stator.
            tau=Point{-y/r,x/r,0}*((side ? 2 : -2)*nu*C/(radius*radius));
        } else {
            double y=p.y-.25-time*speed;
            y-=floor(y);
            d=fmin(y,.5-y);
            if(d<0) continue;
            double decay=exp(-4*pi*pi*nu*time);
            exact={sin(2*pi*y)*decay,speed,0};
            side=y<.25 ? 0 : 1;
            tau={nu*2*pi*decay,0,0};
        }
        auto du=u[k]-exact;
        double w=mass(j)*cell.h*cell.h*cell.h;
        a.sum+=dot(du,du)*w;
        a.area+=w;
        if(d>=eps-1e-13) continue;
        a.near+=dot(du,du)*w;
        a.strip+=w;
        a.total+=1;
        if(s[k].valid) {
            auto dtau=s[k].shear-tau;
            double rel=dot(dtau,dtau)/dot(tau,tau);
            a.shear+=rel;
            a.samples+=1;
            a.peak=fmax(a.peak,rel);
            a.err[side]+=rel;
            a.used[side]+=1;
        }
    }
    out[c]=a;
}
template<bool curved>
void study(int roots,int level,int steps,double dt=.000125) {
    Options o;
    o.grid={roots,level,2};
    o.body.speed=.2;
    o.body.heave=0;
    o.dt=dt;
    // Rigid rotation of the circular cylinder is steady in Eulerian
    // coordinates. Its sampled geometry and wall velocities are fixed.
    o.stationaryBoundary=curved;
    o.viscosity=.002;
    // The rotating annulus is an exact laminar solution. The translating
    // planar shear also verifies that the WALE closure switches off.
    o.wale=curved ? 0. : .5;
    require(roots>=2 && roots<=256 && level>=1 && level<=12 && steps>=0,"invalid test size");
    int n=roots<<(level-1);
    Forest forest(o.grid);
    surface::SurfaceData surface;
    surface.build(surfaceMesh(curved),{},false);
    forest.update(surface.view());
    auto device=forest.mesh();
    double reference=0;
    for(bool enabled:{false,true}) {
        o.wallReconstruction=enabled;
        Flow flow(o,device,initial<curved>,measureWall<curved>);
        flow.advance(steps);
        auto r=flow.report();
        require(!r.pressure.failures && r.finite && r.fluxDivergence<1e-7 && r.mortars>0,"wall projection");
        auto g=flow.grid();
        gpu::DeviceArray<WallSample<double>> s(g.count*27);
        gpu::DeviceArray<Error> local(g.count);
        flow.wallShear(s.data());
        error<curved><<<blocks(g.count),threads>>>(g,1./n,o.body.speed.v,o.viscosity.v,r.time,
                                                   flow.velocity(),s.data(),local.data());
        Error a{};
        for(auto b:local.download()) {
            a.sum+=b.sum; a.area+=b.area; a.near+=b.near; a.strip+=b.strip;
            a.shear+=b.shear; a.samples+=b.samples; a.total+=b.total;
            a.peak=std::max(a.peak,b.peak);
            for(int side=0;side<2;side++) { a.err[side]+=b.err[side]; a.used[side]+=b.used[side]; }
        }
        double near=sqrt(a.near/a.strip);
        std::cout<<(curved ? "annulus" : "channel")<<" n="<<n<<" cells="<<r.leaves
                 <<" mortars="<<r.mortars<<" corrected="<<enabled<<" steps="<<steps<<" dt="<<dt<<" t="<<r.time
                 <<" full_RMS="<<sqrt(a.sum/a.area)<<" strip_RMS="<<near
                 <<" shear_rel="<<sqrt(a.shear/a.samples)<<" peak_rel="<<sqrt(a.peak)
                 <<" wall0="<<sqrt(a.err[0]/a.used[0])<<" wall1="<<sqrt(a.err[1]/a.used[1])
                 <<" probes="<<a.samples<<"/"<<a.total<<" weak="<<r.weakDivergence
                 <<" div="<<r.fluidDivergence<<" flux_div="<<r.fluxDivergence
                 <<" max_eddy="<<r.maxEddy<<'\n';
        if(!enabled) reference=near;
        else {
            require(near<reference && a.samples>0.9*a.total,"near-wall accuracy or coverage");
            double limit=n>=64 ? 0.01 : n>=48 ? 0.02 : 0.04;
            for(int i=0;i<2;i++) require(sqrt(a.err[i]/a.used[i])<limit,"signed wall shear");
            if(!curved) require(r.maxEddy<1e-14,"WALE laminar limit");
        }
    }
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(10);
    if(argc==5 || argc==6) {
        int roots=std::stoi(argv[2]),level=std::stoi(argv[3]),steps=std::stoi(argv[4]);
        double extra=argc==6 ? std::stod(argv[5]) : .000125;
        if(std::string(argv[1])=="channel") study<false>(roots,level,steps,extra);
        else if(std::string(argv[1])=="force") forceStudy(roots,level,steps,argc==6 ? extra : 0);
        else if(std::string(argv[1])=="annulus") study<true>(roots,level,steps,extra);
        else throw std::invalid_argument("expected channel, force or annulus");
    } else {
        require(argc==1,"usage: test_3d_nearwall [channel|annulus|force roots level steps [dt|offset]]");
        study<false>(6,3,40);
        study<true>(6,4,12);
        forceStudy(6,3,32);
        forceStudy(6,3,32,.25);
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
