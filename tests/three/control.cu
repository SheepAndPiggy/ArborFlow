#include <arborflow/three/solver.cuh>
#include <DeviceArray.hpp>
#include "check.hpp"
#include <algorithm>
#include <iomanip>

using namespace arborflow::three;
using arborflow::Dual;
namespace {
template<class T>
__global__ void policy(int tick,double delta,const Probe<T>* state,T* command) {
    // The agent can depend on an observation. No state or action is
    // downloaded by the stepping code and the feedback also propagates AD.
    auto alpha=scalar<T>(Dual(.36+delta,1));
    *command=tick==0 ? alpha : state[0].velocity.y*alpha+(tick%2 ? -.15 : .23);
}
struct Result {
    Report report;
    Probe<Dual> probe;
};
template<class T>
Result loop(Solver<T>& solver,double delta) {
    gpu::DeviceArray<Point> coords;
    coords.upload(std::vector<Point>{{.65,.52,.505},{.38,.5,.5},{2,.25,.25}});
    gpu::DeviceArray<Probe<T>> state(3);
    gpu::DeviceArray<T> action(1);
    for(int i=0;i<6;i++) {
        policy<<<1,1>>>(i,delta,state.data(),action.data());
        solver.advance(4,action.data());
        solver.sample(coords.data(),3,state.data());
    }
    auto stats=solver.report();
    auto result=state.download();
    auto scalar=[](auto a) {return Dual(a);};
    require(scalar(result[0].valid).v==1 && !scalar(result[1].valid).v &&
            !scalar(result[2].valid).v,"fluid, solid and invalid probes");
    auto p=result[0];
    require(stats.finite && stats.changes>0 && !stats.pressure.failures,"RL trajectory");
    return {stats,{{p.velocity.x,p.velocity.y,p.velocity.z},p.pressure,p.valid}};
}
}
int main() {
    Options c;
    c.grid={6,3,2};
    c.dt=.001;
    c.body.origin={.381,.506,.494};
    c.body.stretch=.13;
    DifferentiableFlow solver(c);
    auto base=loop(solver,0);
    solver.reset();
    auto repeat=loop(solver,0);
    closeTo(base.report.energy.v,repeat.report.energy.v,1e-12,"control reset");
    closeTo(base.report.energy.d,repeat.report.energy.d,1e-10,"tangent reset");
    double h=1e-5;
    Flow control(c);
    auto a=loop(control,-h);
    control.reset();
    auto b=loop(control,h);
    auto compare=[h](Dual ref,Dual low,Dual high) {
        double fd=(high.v-low.v)/(2*h);
        double error=std::abs(fd-ref.d)/std::max(1e-9,std::abs(fd));
        std::cout<<" AD="<<ref.d<<" FD="<<fd<<" rel="<<error;
        require(std::isfinite(error) && error<1e-4,"closed-loop sensitivity");
    };
    std::cout<<std::setprecision(12)<<std::unitbuf<<"control steps="<<base.report.step
             <<" changes="<<base.report.changes<<" E="<<base.report.energy.v;
    compare(base.report.energy,a.report.energy,b.report.energy);
    std::cout<<" probe_y="<<base.probe.velocity.y.v;
    compare(base.probe.velocity.y,a.probe.velocity.y,b.probe.velocity.y);
    std::cout<<" pressure="<<base.probe.pressure.v;
    compare(base.probe.pressure,a.probe.pressure,b.probe.pressure);
    std::cout<<'\n';
}
