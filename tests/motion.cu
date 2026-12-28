#include <arborflow/solver.cuh>
#include <DeviceArray.hpp>
#include "check.hpp"
#include <iomanip>
#include <algorithm>
using namespace arborflow;
namespace {
struct Result {
    Diagnostics d;
    std::vector<Node> nodes;
};
Result simulate(Config c, int steps) {
    Solver solver(c);
    solver.advance(steps);
    auto d=solver.diagnostics();
    std::cout<<"n="<<c.n<<" steps="<<steps<<" energy="<<d.energy.v<<" dE="<<d.energy.d
             <<" weak="<<d.weakDivergence<<" internal="<<d.interiorDivergence
             <<" stencil_weak="<<d.stencilWeakDivergence<<" fluid_div="<<d.fluidInteriorDivergence
             <<" flux_div="<<d.fluxDivergence<<" flux_jump="<<d.maxFluxJump
             <<" solid="<<d.solidSlip<<" band="<<d.bandSlip<<" pcg="<<d.maxIterations
             <<" fails="<<d.failures<<'\n';
    require(d.steps==steps && !d.failures && d.weakDivergence<1e-7,"step or projection failed");
    require(d.fluxDivergence<1e-7 && d.maxFluxJump<1e-12,"RT1 mass balance");
    closeTo(d.fluxDivergence,d.weakDivergence,1e-11,"RT1 divergence commuting property");
    gpu::DeviceArray<Node> buffer(9*c.n*c.n);
    solver.snapshot(buffer.data());
    return {d,buffer.download()};
}
void derivative(Config c, int steps, bool speed) {
    if(speed) c.motion.speed.d=1;
    else c.motion.stretch.d=1;
    auto ref=simulate(c,steps);
    require(std::abs(ref.d.energy.d)>1e-6,"degenerate derivative");
    auto perturb=[&](double h) {
        Config p=c;
        Dual& a=speed ? p.motion.speed : p.motion.stretch;
        a={a.v+h,0};
        return simulate(p,steps);
    };
    for(double h:{1e-4,1e-5}) {
        auto a=perturb(-h), b=perturb(h);
        double fd=(b.d.energy.v-a.d.energy.v)/(2*h);
        double rel=std::abs(fd/ref.d.energy.d-1);
        double diff=0, scale=0, pdiff=0, pscale=0, sdiff=0, sscale=0;
        for(size_t i=0;i<ref.nodes.size();i++) {
            auto u=a.nodes[i], v=b.nodes[i], w=ref.nodes[i];
            auto square=[](double x){return x*x;};
            diff+=square((v.velocity.x.v-u.velocity.x.v)/(2*h)-w.velocity.x.d)
                 +square((v.velocity.y.v-u.velocity.y.v)/(2*h)-w.velocity.y.d);
            scale+=square(w.velocity.x.d)+square(w.velocity.y.d);
            pdiff+=square((v.pressure.v-u.pressure.v)/(2*h)-w.pressure.d);
            pscale+=square(w.pressure.d);
            if(u.shearValid && v.shearValid && w.shearValid) {
                sdiff+=square((v.wallShear.v-u.wallShear.v)/(2*h)-w.wallShear.d);
                sscale+=square(w.wallShear.d);
            }
        }
        std::cout<<(speed ? "speed" : "stretch")<<" h="<<h<<" FD="<<fd<<" energy_rel="<<rel
                 <<" velocity_rel="<<sqrt(diff/scale)<<" pressure_rel="<<sqrt(pdiff/pscale)
                 <<" shear_rel="<<sqrt(sdiff/sscale)<<'\n';
        if(h<5e-5) require(rel<1e-4 && sqrt(diff/scale)<1e-4 && sqrt(pdiff/pscale)<1e-4
                          && sqrt(sdiff/sscale)<1e-4,
                          "directional derivative mismatch");
    }
}
}
int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    Config c;
    c.n=24; c.dt=0.0025; c.tolerance=1e-13;
    Config uniform=c;
    uniform.background.x=0.5;
    uniform.motion.speed=0.5;
    uniform.motion.heave=uniform.motion.spin=uniform.motion.stretch=0;
    uniform.motion.x0=0.995;
    auto same=simulate(uniform,12);
    for(auto a:same.nodes) {
        closeTo(a.velocity.x.v,0.5,1e-11,"co-moving x");
        closeTo(a.velocity.y.v,0,1e-11,"co-moving y");
    }
    c.motion.x0=0.985;
    derivative(c,16,false);
    derivative(c,16,true);
    c.motion.x0=0.83;
    c.motion.stretch.d=1;
    auto large=simulate(c,200);
    require(large.d.energy.v>0 && large.d.energy.v<1 && std::isfinite(large.d.energy.d)
            && large.d.solidSlip<1e-3,"large displacement instability");
    c.motion.stretch={0.15-1e-5,0};
    double em=simulate(c,200).d.energy.v;
    c.motion.stretch={0.15+1e-5,0};
    double ep=simulate(c,200).d.energy.v;
    double rel=std::abs((ep-em)/(2e-5*large.d.energy.d)-1);
    std::cout<<"large displacement stretch energy_rel="<<rel<<'\n';
    require(rel<1e-4,"long trajectory derivative");
}
