#include "resolved/statistics.cuh"
#include "check.hpp"
#include <iomanip>

namespace {
using namespace channel_stats;
__global__ void poiseuille(Mesh m,Point* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=m.links.count*nodes)return;
    auto y=m.layer(k/nodes).point(k/nodes,k%nodes).y;
    u[k]={y*(2.-y),0.,0.};
}
void check(Layout l) {
    constexpr double dt=1.e-6;
    Solver<double> flow(l,{.5,.5,{1.,0.,0.},dt});
    gpu::DeviceArray<Point> u(l.count()*nodes);
    poiseuille<<<blocks(int(u.size())),threads>>>(flow.mesh(),u.data());
    flow.initialize(u.data());
    Statistics stats(l);
    auto initial=stats.report(flow,0.);
    closeTo(initial.bulk,2./3,2.e-13,"initial integral");
    double worst=0;
    for(int n:{3,2}) {
        for(int k=0;k<n;k++) {
            flow.advance(1);
            stats.collect(flow);
        }
        auto report=stats.report(flow,n*dt);
        closeTo(report.bulk,2./3,2.e-13,"bulk velocity");
        closeTo(report.volume,2*l.lx*l.lz,1.e-11,"volume");
        closeTo(report.drag,1.,2.e-8,"momentum load");
        require(report.transport<1.e-10 && report.weak<1.e-10,"mean flux");
        auto rows=stats.finish();
        require(int(rows.size())==l.layers()+1,"missing wall profile");
        double prev=-1;
        for(auto a:rows) {
            require(a.y>prev,"wall distance orientation");
            prev=a.y;
            closeTo(a.area,1.,1.e-12,"plane area");
            double v=a.y*(2.-a.y);
            closeTo(a.u,v,2.e-12,"plane velocity");
            closeTo(a.uu,v*v,2.e-12,"second moment");
            closeTo(a.viscous,1.-a.y,2.e-12,"reflected shear");
            closeTo(a.sgs,0.,1.e-13,"spurious SGS");
            closeTo(a.uv,0.,1.e-13,"spurious Reynolds shear");
            closeTo(a.transport,0.,1.e-13,"spurious transport");
            worst=std::max(worst,std::abs(a.viscous+a.y-1));
        }
        closeTo(rows.front().y,0.,1.e-14,"wall ordinate");
        closeTo(rows.back().y,1.,1.e-14,"centre ordinate");
    }
    std::cout<<"layers="<<l.layers()<<" shear_max="<<worst<<'\n';
}
}
int main() {
    std::cout<<std::setprecision(10);
    check({5,3,3,2,2,1.2});
    check({6,8,1,1,3,1.});
}
