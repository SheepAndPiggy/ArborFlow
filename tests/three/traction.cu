#include "channel_stress.cuh"
#include "channel_planes.cuh"
#include "three/momentum.cuh"
#include "three/forest.cuh"
#include "three/channel.cuh"
#include "check.hpp"
#include <iomanip>

using namespace arborflow::three;
namespace {
using arborflow::Dual;
using channel_model::Treatment;
constexpr double nu=.00006864812618,match=.0625;

// Independent scalar bisection in extended precision.
long double shear(long double speed,long double viscosity) {
    if(!speed) return 0;
    long double target=speed*match/viscosity;
    long double lo=0,hi=sqrtl(target);
    for(int j=0;j<88;j++) {
        long double x=(lo+hi)/2,a=.41L*x;
        long double y=x+(expm1l(a)-a-a*a/2-a*a*a/6)/9.8L;
        if(x*y<target) lo=x;
        else hi=x;
    }
    return speed*speed/(hi*hi);
}

__global__ void probeStress(Tangent* out) {
    int i=threadIdx.x;
    double speed=i==0 ? 0 : exp2(double(i-22));
    Tangent v{Dual(.6*speed,.6),3,Dual(-.8*speed,-.8)};
    out[i]=channel_model::stress(v,match,Dual(nu));
}
__global__ void checkInverse(Dual* values) {
    int i=threadIdx.x;
    double u=.125+i;
    double a=.41*u;
    double y=u+(expm1(a)-a-.5*a*a-a*a*a/6)/9.8;
    double slope=1+.41*(expm1(a)-a-.5*a*a)/9.8;
    values[i]=channel_model::velocityPlus(Dual(y,slope));
}
void constitutive() {
    gpu::DeviceArray<Dual> inverse(24);
    checkInverse<<<1,24>>>(inverse.data());
    auto s=inverse.download();
    for(int i=0;i<24;i++) {
        closeTo(s[i].v,.125+i,1e-11,"Spalding profile inversion");
        closeTo(s[i].d,1.,1e-11,"Spalding profile tangent");
    }
    gpu::DeviceArray<Tangent> response(28);
    probeStress<<<1,28>>>(response.data());
    auto values=response.download();
    double worst=0;
    for(int i=0;i<28;i++) {
        long double speed=i==0 ? 0 : exp2l(i-22);
        long double h=1e-5L*speed;
        double expected=shear(speed,nu);
        double derivative=i==0 ? nu/match : (shear(speed+h,nu)-shear(speed-h,nu))/(2*h);
        auto a=values[i];
        closeTo(a.x.v,.6*expected,1e-13*(expected+1),"equilibrium stress");
        closeTo(a.z.v,-.8*expected,1e-13*(expected+1),"spanwise stress");
        closeTo(a.y.v,0,0,"wall-normal traction");
        worst=std::max(worst,fabs(a.x.d/(.6*derivative)-1));
        require(fabs(a.z.d/(-.8*derivative)-1)<2e-8,"spanwise stress derivative");
    }
    std::cout<<"stress derivative relative="<<worst<<'\n';
    require(worst<2e-8,"stress derivative");
}

__global__ void manufactured(Grid g,Point* u,Stress<double>* synthetic) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    auto cell=g.cells[k/nodes];
    double y=cell.node(k%nodes).y-.5;
    u[k]={1.-16*y*y,0.,0.};
    if(synthetic) {
        // A nonzero model stress with an exactly known 1:2 split.
        // Corrupt both ghost traces to catch accidental wall averaging.
        bool solid=fabs(cell.node(13).y-.5)>.25;
        if(solid) u[k].x=99;
        synthetic[k]={};
        synthetic[k].eddy=2*nu;
        synthetic[k].tau.xy=solid ? 123. : -32*y*3*nu;
    }
}
void stressProfile(const mesh3d::DeviceMesh3D& mesh) {
    Topology grid;
    grid.assign(mesh);
    auto g=grid.view();
    constexpr int n=32,bins=n/2+1;
    double ut=sqrt(8*nu);
    gpu::DeviceArray<Point> u(g.count*nodes);
    gpu::DeviceArray<Stress<double>> synthetic(g.count*nodes);
    gpu::DeviceArray<channel_model::Moments> sums(bins);
    Momentum<double> op;
    double error=0;
    for(bool split:{false,true}) {
        manufactured<<<blocks(g.count*nodes),threads>>>(g,u.data(),split ? synthetic.data() : nullptr);
        auto s=split ? synthetic.data() : op.evaluateStress(g,u.data(),nullptr,nu,.5);
        sums.fillBytes(0);
        channel_model::planes<<<blocks(g.count),threads>>>(g,u.data(),s,n,ut,nu,sums.data());
        channel_model::normalize<<<blocks(bins),threads>>>(bins,sums.data());
        auto rows=sums.download();
        if(split) {
            // The artificial solid spike should trip the global guard
            // without being mistaken for a peak in the fluid.
            gpu::DeviceArray<channel_model::Peak> partial(18);
            auto peak=channel_model::peak(g,u.data(),u.data(),u.data(),n,partial);
            require(peak.layer<0 && peak.index>=0 && peak.index<g.count*nodes,"ghost peak index");
            closeTo(peak.maximum,99.*99,0,"global peak");
            closeTo(peak.ghost,peak.maximum,0,"ghost peak");
            closeTo(peak.outer,1.,0,"outer peak");
            closeTo(sqrt(peak.first),1-std::pow(1.-4./n,2),1.e-14,"first fluid layer");
            closeTo(peak.projection,peak.maximum,0,"peak projection");
            closeTo(peak.flux,peak.maximum,0,"peak mass transport");
        }
        for(int i=0;i<bins;i++) {
            double ref=1.-double(i)/(bins-1);
            closeTo(rows[i].area,i==bins-1 ? 1. : 2.,1.e-10,"folded plane area");
            closeTo(rows[i].u*ut,1.-ref*ref,1.e-11,"one-sided analytic velocity");
            closeTo(rows[i].viscous,ref,1.e-11,"one-sided viscous shear");
            closeTo(rows[i].sgs,split ? 2*ref : 0.,1.e-11,"one-sided SGS shear");
            error=std::max(error,std::abs(rows[i].viscous+rows[i].sgs-(split ? 3 : 1)*ref));
        }
    }
    std::cout<<"plane_shear_max="<<error<<'\n';
}

// Give the walls distinct matching speeds and perturb the first fluid
// midpoints. Compare every changed node to the ordinary BDIM stencil.
void gradientProfile(const mesh3d::DeviceMesh3D& mesh,Treatment mode) {
    Topology grid;
    grid.assign(mesh);
    auto g=grid.view();
    Options o;
    o.grid={8,3,2};
    o.viscosity=nu;
    constexpr int n=32;
    constexpr double h=1./n,speed[2]={.75,.55};
    int count=g.count*nodes;
    std::vector<Cell> cells(g.count);
    gpu::check(cudaMemcpy(cells.data(),g.cells,g.count*sizeof(Cell),cudaMemcpyDeviceToHost),"channel cells");
    std::vector<Point> init(count);
    for(int i=0;i<count;i++) {
        auto p=cells[i/nodes].node(i%nodes);
        double u=speed[p.y>.5];
        if(.25-std::abs(p.y-.5)==.5*h) u+=.05*(p.x-.5);
        init[i]={.6*u,0,-.8*u};
    }
    gpu::DeviceArray<Point> projected,baseline(count),adjusted(count);
    gpu::DeviceArray<Boundary<double>> band(count);
    gpu::DeviceArray<double> support(g.count);
    projected.upload(init);
    // The solver initializes both stencils from the projected field
    // before the profile callback touches only two layers per wall.
    baseline.upload(init);
    adjusted.upload(init);
    stationaryPlates(g,nullptr,h,nullptr,0,band.data());
    fluidSupport(g,h,band.data(),support.data());
    channel_model::PlaneStress<double> model;
    if(usesProfile(mode))
        model.reconstruction(Treatment::Profile)(o,g,band.data(),projected.data(),baseline.data());
    else recover(g,h,n,band.data(),support.data(),projected.data(),baseline.data());
    model.reconstruction(mode)(o,g,band.data(),projected.data(),adjusted.data());
    auto before=baseline.download(),after=adjusted.download();
    double delta[2]{},tau[2]{},volume=0;
    int samples[2]{};
    for(int i=0;i<count;i++) {
        auto cell=cells[i/nodes];
        auto p=cell.node(i%nodes);
        int side=p.y>.5;
        double d=.25-std::abs(p.y-.5),dx=after[i].x-before[i].x;
        double w=mass(i%nodes)*cell.h*cell.h*cell.h;
        volume+=w*dx;
        closeTo(after[i].y,before[i].y,0,"normal field changed");
        closeTo(after[i].z-before[i].z,-4.*dx/3,1.e-13,"tangential direction changed");
        if(d==.5*h || d==-.5*h) {
            double u=d>0 ? dx : -dx;
            if(!samples[side]++) delta[side]=u;
            closeTo(u,delta[side],1e-13,"midpoint fluctuations or ghost reflection changed");
        } else closeTo(dx,0.,0.,"endpoint changed");
        if(d==0 && std::abs(cell.node(13).y-.5)<.25) {
            int step=side ? -3 : 3;
            tau[side]+=nu*(-3*after[i].x+4*after[i+step].x-after[i+2*step].x)*w*6/(h*h);
        }
    }
    for(int s=0;s<2;s++) {
        require(samples[s]==18*n*n && std::abs(delta[s])>1e-4,"missing plane correction");
        closeTo(tau[s],.6*shear(speed[s],nu),1e-13,"mean tangential gradient");
    }
    closeTo(volume,0.,1e-13,"mirror momentum balance");
    std::cout<<"gradient bottom="<<tau[0]<<" top="<<tau[1]<<" added_momentum="<<volume<<'\n';
}

// Independent integration of the two fluid-side wall gradients.
Point boundaryIntegral(Grid grid,const Point* field) {
    std::vector<Cell> cells(grid.count);
    std::vector<Point> u(grid.count*nodes);
    gpu::check(cudaMemcpy(cells.data(),grid.cells,cells.size()*sizeof(Cell),cudaMemcpyDeviceToHost),"wall cells");
    gpu::check(cudaMemcpy(u.data(),field,u.size()*sizeof(Point),cudaMemcpyDeviceToHost),"wall velocities");
    Point tau{};
    for(int c=0;c<grid.count;c++) {
        auto a=cells[c];
        int s=a.lo.y==.25 ? 1 : a.lo.y+a.h==.75 ? -1 : 0;
        if(!s) continue;
        for(int t=0;t<9;t++) {
            int i=c*nodes+node(1,s==1?0:2,t%3,t/3);
            for(int j:{0,2})
                tau[j]+=nu*a.h*weight(t%3)*weight(t/3)*(-3*u[i][j]+4*u[i+3*s][j]-u[i+6*s][j]);
        }
    }
    return tau;
}

template<class T>
Load run(const mesh3d::DeviceMesh3D& mesh,Dual viscosity,int steps,Treatment mode,Point* integral=nullptr) {
    Options o;
    o.grid={8,3,2};
    o.dt=.0005;
    o.viscosity=viscosity;
    o.stationaryBoundary=true;
    o.background={.45,0,-.6};
    o.drive.x=.01;
    channel_model::PlaneStress<T> model;
    int stages=0;
    auto apply=[&](const Options& options,WallStage<T> stage) {
        // A Heun step uses the old and predictor states with equal
        // weights. Their reconstructed slopes need not agree at startup.
        if constexpr(std::is_same_v<T,double>) if(integral) {
            auto v=boundaryIntegral(stage.grid,stage.velocity);
            for(int a:{0,2}) (*integral)[a]+=.5*v[a];
            ++stages;
        }
        model(options,stage);
    };
    Solver<T> flow(o,mesh,nullptr,stationaryPlates<T>,apply,model.reconstruction(mode));
    if(mode==Treatment::Stress || mode==Treatment::Enriched)
        model.setup(flow.grid(),32,mode==Treatment::Enriched);
    flow.sampleLoad();
    flow.advance(steps);
    if(integral) require(stages==2,"unexpected traction stage count");
    Load f;
    gpu::check(cudaMemcpy(&f,flow.sampleLoad(),sizeof(f),cudaMemcpyDeviceToHost),"wall force");
    auto a=flow.report();
    require(f.valid && a.finite && a.pressure.failures==0 && a.fluxDivergence<1e-8,"channel trajectory");
    return f;
}
void integrated(Treatment mode) {
    surface::SurfaceData shape;
    shape.build(channelPlates(),{},false);
    Forest forest({8,3,2});
    forest.update(shape.view());
    auto mesh=forest.mesh();
    if(mode==Treatment::Stress) stressProfile(mesh);
    if(usesGradient(mode) && mode!=Treatment::NonEquilibrium) gradientProfile(mesh,mode);
    Point measured{};
    auto initial=run<double>(mesh,nu,1,mode,mode==Treatment::NonEquilibrium ? &measured : nullptr);
    double expected=2*shear(.75,nu);
    double fx=.6*expected,fz=-.8*expected;
    if(mode==Treatment::Enriched) {
        // Independent midpoint integration. Driving changes only the x
        // flux, so the wall traction is no longer parallel to velocity.
        long double a=0,b=0,scale=sqrtl(expected/2)/nu;
        constexpr int samples=131072;
        for(int i=0;i<samples;i++) {
            long double y=match*(i+.5L)/samples;
            long double z=y*scale,d=1-expl(-z/17);
            long double term=(match/samples)/(1+.41L*z*d*d);
            a+=term; b+=y*term;
        }
        fx=2*(nu*.45+.01*b)/a;
        fz=2*(nu*(-.6))/a;
    }
    if(mode==Treatment::NonEquilibrium) {
        fx=measured.x;fz=measured.z;
        require(fx>0 && fz<0,"coupled shear orientation");
    }
    std::cout<<"one step Fx="<<initial.force.x.v<<" Fz="<<initial.force.z.v
             <<" expected_x="<<fx<<" expected_z="<<fz<<" relative="<<fabs(initial.force.x.v/fx-1)<<'\n';
    const double tolerance=mode==Treatment::NonEquilibrium ? 1e-10 : expected*1e-4;
    closeTo(initial.force.x.v,fx,tolerance,"streamwise momentum balance");
    closeTo(initial.force.z.v,fz,tolerance,"spanwise momentum balance");
    closeTo(initial.force.y.v,0.,1e-10,"normal force");
    auto ad=run<Dual>(mesh,{nu,1.},6,mode);
    double h=1e-8;
    auto plus=run<double>(mesh,nu+h,6,mode),minus=run<double>(mesh,nu-h,6,mode);
    double fd=(plus.force.x.v-minus.force.x.v)/(2*h);
    std::cout<<"viscosity tangent="<<ad.force.x.d<<" fd="<<fd
             <<" relative="<<fabs(ad.force.x.d/fd-1)<<'\n';
    require(fabs(ad.force.x.d/fd-1)<1e-4,"traction path tangent");
}
}
int main() try {
    std::cout<<std::unitbuf<<std::setprecision(12);
    constitutive();
    integrated(Treatment::Stress);
#if __has_include(<SurfaceQueries3D.cuh>)
    integrated(Treatment::Enriched);
    integrated(Treatment::NonEquilibrium);
#endif
    integrated(Treatment::Profile);
    integrated(Treatment::Gradient);
    integrated(Treatment::ProfileGradient);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
