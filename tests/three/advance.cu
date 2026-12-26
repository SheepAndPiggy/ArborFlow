#include <diffibm/three/solver.cuh>
#include <DeviceArray.hpp>
#include "check.hpp"
#include <iomanip>
#include <algorithm>
#include <string_view>

using namespace diffibm::three;
namespace {
template<class T> Load load(Solver<T>& solver) {
    Load out;
    gpu::check(cudaMemcpy(&out,solver.sampleLoad(),sizeof(out),cudaMemcpyDeviceToHost),"test load");
    return out;
}
void valid(const Report& a) {
    require(a.finite && !a.pressure.failures && a.maxSpeed<5,"invalid 3D trajectory");
    require(a.weakDivergence<1e-7 && a.fluxDivergence<1e-7,"3D continuity residual");
    require(a.mortars>0 && a.minH<a.maxH,"3D mesh must be nonuniform");
    closeTo(a.fluxDivergence,a.weakDivergence,1e-10,"3D RT1 commuting divergence");
}
__global__ void compare(Grid a,Grid b,int step,int* failed) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<a.count && (a.codes[c]!=b.codes[c] || a.levels[c]!=b.levels[c])) atomicCAS(failed,0,step+1);
}
__global__ void errors(int n,const Tangent* u,const Point* minus,const Point* plus,
                       double h,double2* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto d=tangent(u[i]),err=(plus[i]-minus[i])*(.5/h)-d;
    out[i]={dot(err,err),dot(d,d)};
}
void derivative(bool stretch,bool wake=false,bool longMotion=false,double h=1e-6) {
    Options cfg;
    int steps=longMotion ? 2200 : 24;
    if(longMotion) {
        // The public ellipsoid case. Cross a seam, using the documented
        // 40-step load windows, with an independently generated mesh per run.
        cfg.dt=.00075;
        std::cout<<"long stretch h="<<h<<" steps="<<steps<<" dt="<<cfg.dt<<'\n';
    } else {
        cfg.grid={6,3,2};
        cfg.body.origin={.987,.483,.516};
        cfg.body.speed=.7;
        cfg.body.radius=.123;
        cfg.dt=.001;
    }
    if(wake) {
        cfg.wakeTolerance=.08;
        cfg.adaptEvery=4;
    }
    auto& p=stretch ? cfg.body.stretch : cfg.wale;
    p.d=1;
    DifferentiableFlow ref(cfg);
    p.d=0;
    p.v-=h;
    Flow minus(cfg);
    p.v+=2*h;
    Flow plus(cfg);
    require(!load(ref).valid && !load(minus).valid && !load(plus).valid,"load needs an interval");
    gpu::DeviceArray<int> failed(1);
    failed.fillBytes(0);
    double loadError=0,loadNorm=0,energyError=0,energyNorm=0;
    for(int step=0;step<=steps;step++) {
        if(step) { ref.advance(1); minus.advance(1); plus.advance(1); }
        Grid g=ref.grid();
        for(auto m:{minus.grid(),plus.grid()}) {
            if(m.count!=g.count) throw std::runtime_error("different leaf count at step "+std::to_string(step));
            compare<<<(g.count+127)/128,128>>>(g,m,step,failed.data());
        }
        if(longMotion && step && step%40==0) {
            auto l=load(ref),lower=load(minus),upper=load(plus);
            require(l.valid && lower.valid && upper.valid,"invalid force window");
            for(int j=0;j<3;j++) {
                double fd=(upper.force[j].v-lower.force[j].v)/(2*h);
                loadError+=std::pow(fd-l.force[j].d,2);
                loadNorm+=fd*fd;
            }
            auto a=ref.report(),b=minus.report(),c=plus.report();
            valid(a); valid(b); valid(c);
            double fd=(c.energy.v-b.energy.v)/(2*h);
            energyError+=std::pow(fd-a.energy.d,2);
            energyNorm+=fd*fd;
            if(step%400==0 || step==steps)
                std::cout<<"step="<<step<<" changes="<<a.changes<<" window_force_rel="
                         <<sqrt(loadError/loadNorm)<<" history_E_rel="<<sqrt(energyError/energyNorm)<<'\n';
        }
    }
    int mismatch=failed.download()[0];
    if(mismatch) throw std::runtime_error("different Morton histories at step "+std::to_string(mismatch-1));
    if(longMotion)
        require(sqrt(energyError/energyNorm)<1e-4 && sqrt(loadError/loadNorm)<1e-4,
                "long-run energy or force derivative");
    auto a=ref.report(),b=minus.report(),c=plus.report();
    valid(a); valid(b); valid(c);
    auto l=load(ref),lower=load(minus),upper=load(plus);
    require(l.valid && lower.valid && upper.valid,"force interval");
    double fErr=0,fRef=0;
    for(int j=0;j<3;j++) {
        double derivative=(upper.force[j].v-lower.force[j].v)/(2*h);
        fErr+=std::pow(derivative-l.force[j].d,2);
        fRef+=derivative*derivative;
    }
    std::cout<<"force FD_relative="<<sqrt(fErr/fRef)<<" Fx="<<l.force.x.v<<" dFx="<<l.force.x.d<<'\n';
    require(sqrt(fErr/fRef)<1e-4,"load derivative");
    closeTo(load(ref).force.x.v,l.force.x.v,0,"same-step force");
    require(a.changes>0 && a.maxEddy>0 && a.subgridLoss>0,"dynamic LES must be active");
    double fd=(c.energy.v-b.energy.v)/(2*h);
    double rel=std::abs(fd/a.energy.d-1);
    int n=27*a.leaves;
    gpu::DeviceArray<double2> norms(n);
    errors<<<(n+127)/128,128>>>(n,ref.velocity(),minus.velocity(),plus.velocity(),h,norms.data());
    double sum=0,den=0;
    for(auto e:norms.download()) {sum+=e.x;den+=e.y;}
    std::cout<<(wake ? "wake " : "")<<(stretch ? "stretch" : "wale")<<" steps="<<a.step<<" changes="<<a.changes
             <<" leaves="<<a.leaves<<" subgrid="<<a.subgridLoss<<" E="<<a.energy.v<<" dE="<<a.energy.d
             <<" FD="<<fd<<" E_rel="<<rel<<" field_rel="<<sqrt(sum/den)<<" weak="<<a.weakDivergence<<'\n';
    require(std::abs(a.energy.d)>1e-10 && rel<1e-4 && sqrt(sum/den)<1e-4,"3D derivative");
    if(stretch && !longMotion) {
        ref.reset();
        require(!load(ref).valid,"stale force after reset");
        ref.advance(24);
        auto duplicate=ref.report();
        valid(duplicate);
        closeTo(duplicate.energy.v,a.energy.v,1e-13,"reset energy");
        closeTo(duplicate.energy.d,a.energy.d,1e-11,"reset derivative");
        require(duplicate.changes==a.changes,"reset mesh history");
    }
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(12);
    if(argc!=1) {
        require(argc==3 && std::string_view(argv[1])=="--long","usage: test_3d_advance [--long h]");
        double h=std::stod(argv[2]);
        require(h>0 && std::isfinite(h),"positive perturbation required");
        derivative(true,false,true,h);
        return 0;
    }
    Options cfg;
    cfg.grid={6,3,1};
    cfg.dt=.002;
    cfg.body.origin={.976,.511,.489};
    cfg.body.spin=cfg.body.stretch=cfg.body.heave=0.;
    cfg.body.speed=cfg.background.x=0.5;
    Flow uniform(cfg);
    load(uniform);
    uniform.advance(40);
    auto l=load(uniform);
    require(l.valid && l.interval==40*cfg.dt,"co-moving load interval");
    closeTo(l.force.x.v,0,1e-10,"co-moving load");
    closeTo(l.fluidVolume.v,1-4*std::acos(-1.)/3*std::pow(cfg.body.radius.v,3),1e-14,"sphere volume");
    auto d=uniform.report();
    valid(d);
    require(d.changes>0,"expected adaptive motion");
    std::cout<<"co-moving changes="<<d.changes<<" solid_slip="<<d.solidSlip
             <<" band_slip="<<d.bandSlip<<" flux_div="<<d.fluxDivergence<<'\n';
    closeTo(d.solidSlip+d.bandSlip,0,1e-11,"co-moving wall");
    closeTo(d.energy.v,d.volume*0.125,1e-11,"co-moving energy");
    cfg.immersed=false;
    cfg.adaptEvery=0;
    cfg.drive.y={-.04,1};
    DifferentiableFlow driven(cfg);
    load(driven);
    driven.advance(5);
    auto free=load(driven);
    require(free.valid,"unobstructed momentum balance");
    closeTo(free.fluidMomentum.y.v,-.04*.01,1e-13,"uniform drive");
    closeTo(free.fluidMomentum.y.d,.01,1e-13,"drive tangent");
    closeTo(std::abs(free.force.y.v)+std::abs(free.force.y.d),0,1e-10,"spurious unbounded force");
    derivative(true);
    derivative(false);
    derivative(true,true);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
