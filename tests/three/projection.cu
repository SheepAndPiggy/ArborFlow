#include "three/forest.cuh"
#include "three/projection.cuh"
#include "check.hpp"
#include <iomanip>
#include <algorithm>
#include <vector>
using namespace diffibm;
using namespace diffibm::three;
namespace {
template<class T>
__global__ void setup(Grid g,Vec<T>* u,double* w,double* dw,double delta) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*27) return;
    auto x=g.cells[k/27].node(k%27);
    Point p=x-Point{0.375+delta,0.5,0.5};
    // Use a smooth level set even at the grid node at the sphere center.
    // The radial distance alone has a cusp and spoils a centered FD sweep.
    double t=20*(dot(p,p)-.125*.125)/(2*.125);
    double m=0.5*(1+tanh(t));
    w[k]=0.0001+0.9999*m;
    if(dw) dw[k]=-0.9999*40*m*(1-m)*p.x/.125;
    // Non-solenoidal field and a cell-local jump so that both volume
    // and mortar contributions are needed.
    double z=sin(2*pi*x.x)*cos(2*pi*x.y);
    double jump=sin(13.*k)*0.15;
    if constexpr(std::is_same_v<T,double>)
        u[k]={z*(1+delta),jump-delta*z,sin(2*pi*x.z)+delta*jump};
    else u[k]={{z,z},{jump,-z},{sin(2*pi*x.z),jump}};
}
__global__ void verify(Grid g,const Tangent* u,double* errors) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    for(int t=0;t<2;t++) {
        auto r=divergence(g,u,c,t);
        double a=0;
        for(double v:r.v) a+=v*v;
        double h=g.cells[c].h;
        errors[2*c+t]=a/(h*h*h);
    }
}
}
int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    Forest forest({6,3,1});
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    gpu::DeviceArray<Frame> frame(1);
    setFrame({},step.data(),1,frame.data());
    forest.update(frame.data());
    Topology mesh;
    mesh.assign(forest.mesh());
    auto g=mesh.view();
    int n=g.count, size=27*n;
    gpu::DeviceArray<double> w(size),dw(size),errors(2*n);
    gpu::DeviceArray<Tangent> u(size);
    gpu::DeviceArray<Point> v(size);
    setup<<<blocks(size),threads>>>(g,u.data(),w.data(),dw.data(),0);
    Projection solver({1e-12,1200});
    solver.prepare(g,w.data(),dw.data());
    solver.project(u.data());
    verify<<<blocks(n),threads>>>(g,u.data(),errors.data());
    auto output=u.download();
    auto residual=errors.download();
    double primal=0,deriv=0;
    for(int c=0;c<n;c++) {
        primal+=residual[2*c];
        deriv+=residual[2*c+1];
    }
    auto status=[&](const Projection& engine) {
        SolveStats s;
        gpu::check(cudaMemcpy(&s,engine.stats(),sizeof(s),cudaMemcpyDeviceToHost),"PCG report");
        return s;
    };
    SolveStats report=status(solver);
    std::cout<<"cells="<<n<<" iterations="<<report.maximum<<" failures="<<report.failures
             <<" weak="<<sqrt(primal)<<" tangent="<<sqrt(deriv)<<'\n';
    require(!report.failures && report.calls==2,"two successful projection solves");
    require(sqrt(primal)<1e-7 && sqrt(deriv)<1e-7,"pressure residual");
    Projection reference({1e-12,1200,0});
    setup<<<blocks(size),threads>>>(g,u.data(),w.data(),dw.data(),0);
    reference.prepare(g,w.data(),dw.data());
    reference.project(u.data());
    auto baseline=u.download();
    double parity=0;
    for(int k=0;k<size;k++) for(int a=0;a<3;a++) {
        double e=std::abs(baseline[k][a].v-output[k][a].v);
        double t=std::abs(baseline[k][a].d-output[k][a].d);
        require(e<1e-8 && t<1e-8,"preconditioner changed solution");
        parity=std::max({parity,e,t});
    }
    require(status(reference).failures==0 && report.maximum<status(reference).maximum,
            "multilevel should reduce iterations on the reference sphere");
    std::cout<<"block_only="<<status(reference).maximum<<" parity_max="<<parity<<'\n';
    auto perturbed=[&](double delta) {
        setup<<<blocks(size),threads>>>(g,v.data(),w.data(),nullptr,delta);
        solver.prepare(g,w.data(),nullptr,false);
        solver.project(v.data());
        return v.download();
    };
    for(double h:{1e-4,1e-5}) {
        auto minus=perturbed(-h),plus=perturbed(h);
        long double numerator=0,denominator=0;
        for(int k=0;k<size;k++) for(int i=0;i<3;i++) {
            double b=output[k][i].d;
            double a=(plus[k][i]-minus[k][i])/(2*h);
            numerator+=(a-b)*(a-b);
            denominator+=b*b;
        }
        std::cout<<"h="<<h<<" tangent_rel="<<sqrt(numerator/denominator)<<'\n';
        if(h<1e-4) require(sqrt(numerator/denominator)<1e-6,"implicit differentiation");
    }
    require(!status(solver).failures,"perturbed pressure solve");
    // A constant sequence should use its first solution for later solves,
    // including after wraparound of the four-entry history ring.
    Projection repeated({1e-11,1200});
    auto repeat=[&](Stage stage) {
        setup<<<blocks(size),threads>>>(g,v.data(),w.data(),nullptr,0.);
        repeated.project(v.data(),stage);
    };
    setup<<<blocks(size),threads>>>(g,v.data(),w.data(),nullptr,0.);
    repeated.prepare(g,w.data());
    repeat(Stage::Predictor);
    int cold=status(repeated).iterations;
    repeat(Stage::Corrector);
    for(int k=0;k<6;k++) { repeat(Stage::Predictor); repeat(Stage::Corrector); }
    auto history=status(repeated);
    std::cout<<"initial="<<cold<<" repeated="<<history.iterations-cold<<'\n';
    require(cold>10 && history.iterations-cold<cold && history.failures==0,"pressure history");
    repeated.prepare(g,w.data()); // a layout reset must discard even a same-size history
    repeat(Stage::Predictor);
    require(status(repeated).iterations-history.iterations==cold,"obsolete pressure history");
    Projection limited({1e-12,1});
    setup<<<blocks(size),threads>>>(g,v.data(),w.data(),nullptr,1e-5);
    limited.prepare(g,w.data());
    limited.project(v.data());
    require(status(limited).failures==1,"CG iteration failure signal");
}
