#include <arborflow/solver.cuh>
#include <DeviceArray.hpp>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <cmath>

using namespace arborflow;
namespace {
template<class T> T number(std::string_view text) {
    T v;
    auto end=text.data()+text.size();
    auto r=std::from_chars(text.data(),end,v);
    if(r.ec!=std::errc{} || r.ptr!=end) throw std::invalid_argument("invalid number");
    return v;
}
void save(const char* path, const Solver& solver, int n) {
    std::ofstream file(path);
    file.exceptions(std::ios::badbit|std::ios::failbit);
    gpu::DeviceArray<Node> nodes(9*n*n);
    solver.snapshot(nodes.data());
    file<<"x,y,u,v,du,dv,p_modified,dp_modified,mu0,dmu0,shear_valid,wall_shear,dwall_shear,u_projected,v_projected,du_projected,dv_projected\n"<<std::setprecision(17);
    for(auto a:nodes.download())
        file<<a.x<<','<<a.y<<','<<a.velocity.x.v<<','<<a.velocity.y.v<<','
            <<a.velocity.x.d<<','<<a.velocity.y.d<<','<<a.pressure.v<<','
            <<a.pressure.d<<','<<a.mu0.v<<','<<a.mu0.d<<','
            <<a.shearValid<<','<<a.wallShear.v<<','<<a.wallShear.d<<','
            <<a.projected.x.v<<','<<a.projected.y.v<<','<<a.projected.x.d<<','<<a.projected.y.d<<'\n';
    file.close();
}
}
int main(int argc, char** argv) try {
    Config c;
    int steps=40;
    std::string_view seed="stretch";
    const char* path=nullptr;
    for(int i=1;i<argc;i++) {
        std::string_view key=argv[i];
        if(key=="--help") {
            std::cout<<"arborflow_run [--n N] [--steps K] [--dt DT] [--nu NU] [--background U]\n"
                     <<"  [--radius R] [--speed U] [--heave H] [--spin W] [--stretch A]\n"
                     <<"  [--seed stretch|speed|heave|spin|radius|nu|none] [--csv FILE]\n";
            return 0;
        }
        if(++i==argc) throw std::invalid_argument("missing argument");
        if(key=="--n") c.n=number<int>(argv[i]);
        else if(key=="--steps") steps=number<int>(argv[i]);
        else if(key=="--dt") c.dt=number<double>(argv[i]);
        else if(key=="--nu") c.viscosity=number<double>(argv[i]);
        else if(key=="--background") c.background.x=number<double>(argv[i]);
        else if(key=="--radius") c.motion.radius=number<double>(argv[i]);
        else if(key=="--speed") c.motion.speed=number<double>(argv[i]);
        else if(key=="--heave") c.motion.heave=number<double>(argv[i]);
        else if(key=="--spin") c.motion.spin=number<double>(argv[i]);
        else if(key=="--stretch") c.motion.stretch=number<double>(argv[i]);
        else if(key=="--seed") seed=argv[i];
        else if(key=="--csv") path=argv[i];
        else throw std::invalid_argument("unknown argument, see --help");
    }
    if(seed=="stretch") c.motion.stretch.d=1;
    else if(seed=="speed") c.motion.speed.d=1;
    else if(seed=="heave") c.motion.heave.d=1;
    else if(seed=="spin") c.motion.spin.d=1;
    else if(seed=="radius") c.motion.radius.d=1;
    else if(seed=="nu") c.viscosity.d=1;
    else if(seed!="none") throw std::invalid_argument("unknown derivative seed");
    Solver s(c);
    s.advance(steps);
    auto a=s.diagnostics();
    std::cout<<std::setprecision(12)<<"n="<<c.n<<" steps="<<a.steps<<" time="<<a.time
             <<" energy="<<a.energy.v;
    if(seed!="none") std::cout<<" d_energy_d_"<<seed<<'='<<a.energy.d;
    std::cout
             <<" weak_div="<<a.weakDivergence<<" interior_div="<<a.interiorDivergence
             <<" stencil_weak_div="<<a.stencilWeakDivergence<<" fluid_div="<<a.fluidInteriorDivergence
             <<" flux_div="<<a.fluxDivergence<<" flux_jump="<<a.maxFluxJump
             <<" solid_slip="<<a.solidSlip<<" band_slip="<<a.bandSlip
             <<" pcg_max="<<a.maxIterations<<" failures="<<a.failures<<'\n';
    if(a.failures || !std::isfinite(a.fluxDivergence) || !std::isfinite(a.energy.v) || !std::isfinite(a.energy.d) ||
       !std::isfinite(a.stencilWeakDivergence) || !std::isfinite(a.fluidInteriorDivergence) ||
       !std::isfinite(a.interiorDivergence) || !std::isfinite(a.weakDivergence))
        throw std::runtime_error("invalid run, check time step and pressure convergence");
    if(path) save(path,s,c.n);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"ArborFlow: "<<e.what()<<'\n';
    return 1;
}
