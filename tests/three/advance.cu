#include <diffibm/three/solver.cuh>
#include <DeviceArray.hpp>
#include "check.hpp"
#include <iomanip>
#include <algorithm>

using namespace diffibm::three;
namespace {
void valid(const Report& a) {
    require(a.finite && !a.pressure.failures && a.maxSpeed<5,"invalid 3D trajectory");
    require(a.weakDivergence<1e-7 && a.fluxDivergence<1e-7,"3D continuity residual");
    require(a.mortars>0 && a.minH<a.maxH,"3D mesh must be nonuniform");
    closeTo(a.fluxDivergence,a.weakDivergence,1e-10,"3D RT1 commuting divergence");
}
__global__ void compare(Grid a,Grid b,int* failed) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<a.count && (a.codes[c]!=b.codes[c] || a.levels[c]!=b.levels[c])) atomicExch(failed,1);
}
__global__ void errors(int n,const Tangent* u,const Point* minus,const Point* plus,
                       double h,double2* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto d=tangent(u[i]),err=(plus[i]-minus[i])*(.5/h)-d;
    out[i]={dot(err,err),dot(d,d)};
}
void derivative(bool stretch) {
    Options cfg;
    cfg.grid={6,3,2};
    cfg.body.origin={.987,.483,.516};
    cfg.body.speed=.7;
    cfg.body.radius=.123;
    cfg.dt=.001;
    double h=1e-6;
    auto& p=stretch ? cfg.body.stretch : cfg.wale;
    p.d=1;
    DifferentiableFlow ref(cfg);
    p.d=0;
    p.v-=h;
    Flow minus(cfg);
    p.v+=2*h;
    Flow plus(cfg);
    gpu::DeviceArray<int> failed(1);
    failed.fillBytes(0);
    for(int step=0;step<=24;step++) {
        if(step) { ref.advance(1); minus.advance(1); plus.advance(1); }
        Grid g=ref.grid();
        for(auto m:{minus.grid(),plus.grid()}) {
            require(m.count==g.count,"topology changed under FD perturbation");
            compare<<<(g.count+127)/128,128>>>(g,m,failed.data());
        }
    }
    require(failed.download()[0]==0,"different Morton histories");
    auto a=ref.report(),b=minus.report(),c=plus.report();
    valid(a); valid(b); valid(c);
    require(a.changes>0 && a.maxEddy>0 && a.subgridLoss>0,"dynamic LES must be active");
    double fd=(c.energy.v-b.energy.v)/(2*h);
    double rel=std::abs(fd/a.energy.d-1);
    int n=27*a.leaves;
    gpu::DeviceArray<double2> norms(n);
    errors<<<(n+127)/128,128>>>(n,ref.velocity(),minus.velocity(),plus.velocity(),h,norms.data());
    double sum=0,den=0;
    for(auto e:norms.download()) {sum+=e.x;den+=e.y;}
    std::cout<<(stretch ? "stretch" : "wale")<<" steps="<<a.step<<" changes="<<a.changes
             <<" leaves="<<a.leaves<<" subgrid="<<a.subgridLoss<<" E="<<a.energy.v<<" dE="<<a.energy.d
             <<" FD="<<fd<<" E_rel="<<rel<<" field_rel="<<sqrt(sum/den)<<" weak="<<a.weakDivergence<<'\n';
    require(std::abs(a.energy.d)>1e-10 && rel<1e-4 && sqrt(sum/den)<1e-4,"3D derivative");
    if(stretch) {
        ref.reset();
        ref.advance(24);
        auto duplicate=ref.report();
        valid(duplicate);
        closeTo(duplicate.energy.v,a.energy.v,1e-13,"reset energy");
        closeTo(duplicate.energy.d,a.energy.d,1e-11,"reset derivative");
        require(duplicate.changes==a.changes,"reset mesh history");
    }
}
}
int main() {
    std::cout<<std::unitbuf<<std::setprecision(12);
    Options cfg;
    cfg.grid={6,3,1};
    cfg.dt=.002;
    cfg.body.origin={.976,.511,.489};
    cfg.body.spin=cfg.body.stretch=cfg.body.heave=0.;
    cfg.body.speed=cfg.background.x=0.5;
    Flow uniform(cfg);
    uniform.advance(40);
    auto d=uniform.report();
    valid(d);
    require(d.changes>0,"expected adaptive motion");
    std::cout<<"co-moving changes="<<d.changes<<" solid_slip="<<d.solidSlip
             <<" band_slip="<<d.bandSlip<<" flux_div="<<d.fluxDivergence<<'\n';
    closeTo(d.solidSlip+d.bandSlip,0,1e-11,"co-moving wall");
    closeTo(d.energy.v,d.volume*0.125,1e-11,"co-moving energy");
    derivative(true);
    derivative(false);
}
