#include <arborflow/solver.cuh>
#include <DeviceArray.hpp>
#include "check.hpp"
#include <numbers>
#include <iomanip>
using namespace arborflow;
using std::numbers::pi;
namespace {
std::vector<Node> solve(int n, int steps, double time, double nu, Initial initial) {
    Config c;
    c.motion.radius=0;
    c.n=n;
    c.dt=time/steps;
    c.viscosity=nu;
    c.initial=initial;
    c.maxIterations=5*n+40;
    c.tolerance=1e-13;
    Solver solver(c);
    solver.advance(steps);
    auto d=solver.diagnostics();
    std::cout<<"n="<<n<<" steps="<<steps<<" pcg="<<d.maxIterations<<" fails="<<d.failures
             <<" weak="<<d.weakDivergence<<" interior="<<d.interiorDivergence;
    require(!d.failures && d.weakDivergence<1e-8,"invalid projection");
    gpu::DeviceArray<Node> out(n*n*9);
    solver.snapshot(out.data());
    return out.download();
}
double error(const std::vector<Node>& a, const std::vector<Node>& b) {
    double sum=0;
    for(size_t i=0;i<a.size();i++) {
        double dx=a[i].velocity.x.v-b[i].velocity.x.v;
        double dy=a[i].velocity.y.v-b[i].velocity.y.v;
        double w=(i%3==1 ? 4. : 1.)*(i/3%3==1 ? 4. : 1.)/4;
        sum+=w*(dx*dx+dy*dy);
    }
    return sqrt(sum/a.size());
}
}
int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    double previous=0, order=0;
    // dt fixed across grids. Exact Taylor-Green velocity at the GLL nodes.
    for(int n:{8,16,32,64}) {
        double time=0.02, nu=0.002;
        auto a=solve(n,80,time,nu,Initial::TaylorGreen);
        auto b=a;
        double decay=exp(-8*pi*pi*nu*time);
        for(auto& z:b)
            z.velocity={decay*sin(2*pi*z.x)*cos(2*pi*z.y),-decay*cos(2*pi*z.x)*sin(2*pi*z.y)};
        double e=error(a,b);
        order=previous ? log2(previous/e) : 0;
        std::cout<<" TGV_L2="<<e<<" order="<<order<<'\n';
        previous=e;
    }
    require(order>2 && previous<1e-3,"spatial convergence");
    // Same spatial operator, successive differences cancel spatial truncation.
    std::vector<Node> old;
    previous=0;
    for(int steps:{10,20,40,80,160,320}) {
        auto a=solve(12,steps,0.04,0.01,Initial::Shear);
        if(!old.empty()) {
            double e=error(a,old);
            order=previous ? log2(previous/e) : 0;
            std::cout<<" shear_delta="<<e<<" order="<<order;
            previous=e;
        }
        std::cout<<'\n';
        old=std::move(a);
    }
    require(order>1.8 && order<2.2,"time convergence");
}
