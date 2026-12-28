#include <arborflow/three/solver.cuh>
#include "sphere.hpp"
#include "check.hpp"
#include <iomanip>
#include <memory>
#include <string>

using namespace arborflow::three;
namespace {
Load sample(Flow& flow) {
    Load a;
    gpu::check(cudaMemcpy(&a,flow.sampleLoad(),sizeof(a),cudaMemcpyDeviceToHost),"steady drag");
    return a;
}

// Low-Reynolds-number flow driven by a uniform force per unit fluid
// volume. Restore the missing pressure gradient on the displaced volume
// before comparing with the resistance of a periodic sphere array.
int run(int roots,int rings,unsigned layers,int limit,double diffusive) {
    require(roots>=6 && roots<=32 && rings>=16 && rings<=192 && layers>=1 && layers<=8 &&
            limit>0 && diffusive>0 && diffusive<=.005,"invalid drag parameters");
    int n=4*roots;
    Options o;
    o.grid={roots,3,layers};
    o.dt=diffusive/(n*n);
    o.viscosity=1.;
    o.wale=0.;
    o.drive.x=.1;
    o.background.x=.025;
    o.body.origin={.387345,.5037035,.4913585};
    o.body.speed=o.body.heave=o.body.spin=o.body.stretch=0;
    double r=.125,c=4*pi*r*r*r/3;
    double K=1/(1-1.7601*cbrt(c)+c-1.5593*c*c);
    Flow flow(o,sphere(o.body.origin,r,rings));
    auto load=sample(flow);
    auto initial=flow.report();
    std::cout<<"# roots="<<roots<<" rings="<<rings<<" layers="<<layers<<" n="<<n<<" D="<<diffusive
             <<" dt="<<o.dt<<" leaves="<<initial.leaves<<" K="<<K<<" V="<<1-load.fluidVolume.v
             <<" U0="<<load.fluidMomentum.x.v<<'\n';
    std::cout<<"step,t,bulk,maxspeed,drag,pressure,viscous,K_momentum,K_surface,drive_balance,"
                "surface_balance,pressure_iters,flux_div,coverage,change_per_step,"
                "radial_pressure,radial_viscous,K_radial,radial_balance\n";
    int window=std::max(1,int(.02/o.dt)),step=0,old=initial.pressure.iterations,consecutive=0;
    while(step<limit) {
        int count=std::min(limit-step,consecutive ? 1 : window);
        double last=load.fluidMomentum.x.v;
        flow.advance(count);
        auto a=flow.report();
        step+=count;
        load=sample(flow);
        require(a.finite && !a.pressure.failures && load.valid && a.fluxDivergence<1.e-7 &&
                a.maxSpeed<1. && !a.changes,"invalid drag trajectory");
        double u=load.fluidMomentum.x.v;
        double displaced=o.drive.x.v*(1-load.fluidVolume.v);
        double drag=load.force.x.v+displaced;
        double stokes=6*pi*r*u*o.viscosity.v;
        SurfaceLoad<double> f;
        gpu::check(cudaMemcpy(&f,flow.surfaceLoad().total,sizeof(f),cudaMemcpyDeviceToHost),"steady stress");
        require(f.valid,"incomplete wall quadrature");
        double surface=f.pressureForce.x+f.viscousForce.x+displaced;
        SurfaceLoad<double> curved;
        auto view=flow.surfaceLoad(SurfaceRule::Stokes);
        gpu::check(cudaMemcpy(&curved,view.total,sizeof(curved),cudaMemcpyDeviceToHost),"radial stress");
        require(curved.valid,"incomplete radial quadrature");
        double radial=curved.pressureForce.x+curved.viscousForce.x+displaced;
        double balance=drag/o.drive.x.v-1,change=std::abs(u-last)/u/count;
        std::cout<<a.step<<','<<a.time<<','<<u<<','<<a.maxSpeed<<','<<drag<<','<<f.pressureForce.x
                 <<','<<f.viscousForce.x<<','<<drag/stokes<<','<<surface/stokes<<','<<balance<<','
                 <<surface/drag-1<<','<<(a.pressure.iterations-old)/(2.*count)<<','<<a.fluxDivergence
                 <<','<<f.coverage<<','<<change<<','<<curved.pressureForce.x<<','<<curved.viscousForce.x
                 <<','<<radial/stokes<<','<<radial/drag-1<<'\n';
        old=a.pressure.iterations;
        // Confirm a small window slope with three consecutive single
        // steps. Do not normalize by the reference drag in this test.
        if(change<3.e-10 && std::abs(balance)<5.e-5) ++consecutive;
        else consecutive=0;
        if(consecutive>=4) return 0;
    }
    std::cerr<<"steady flow was not reached before the step limit\n";
    return 2;
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(14);
    if(argc!=6) throw std::invalid_argument("bench_3d_drag roots rings layers step_limit diffusive_CFL");
    return run(std::stoi(argv[1]),std::stoi(argv[2]),std::stoul(argv[3]),std::stoi(argv[4]),std::stod(argv[5]));
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
