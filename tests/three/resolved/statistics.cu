#include "resolved/planes.cuh"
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

// Integration fixture only. Squaring the tangential Q2 variation produces
// a quartic that the three GLL nodes per direction cannot integrate exactly.
__global__ void polynomial(Mesh m,Point* u,Pressure* q) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=m.links.count*nodes)return;
    auto cell=m.layer(k/nodes);
    auto p=cell.point(k/nodes,k%nodes);
    double centre=cell.lo+.5*cell.h.y,sign=centre<1.?1.:-1.;
    double d=1.+sign*(p.y-1.);
    double a=p.x*p.z/(m.layout.lx*m.layout.lz);
    double b=d*d;
    if(m.layout.cubicNormal && cell.wall)b*=2.-d/cell.h.y;
    u[k]={d*(2.-d)*a*a,sign*b*a*a,2.*d*(2.-d)*a*a};
    if(k%nodes==0) {
        Pressure v{};
        v.v[0]=(1.+sign*(centre-1.))*2./3.;
        v.v[2]=sign*cell.h.y/(3.*rt3);
        q[k/nodes]=v;
    }
}

void checkMoments(Layout l) {
    ChannelGrid grid(l);
    int n=nodes*l.count(),bins=l.layers()+1+extraPlanes;
    gpu::DeviceArray<Point> u(n),flux(n),load(l.wallNodes());
    gpu::DeviceArray<Stress<double>> stress(n);
    gpu::DeviceArray<Pressure> q(l.count());
    gpu::DeviceArray<Moments> rows(bins);
    flux.fillBytes(0);load.fillBytes(0);stress.fillBytes(0);rows.fillBytes(0);
    polynomial<<<blocks(n),threads>>>(grid.view(),u.data(),q.data());
    for(int i=0;i<3;i++)
        sampleMoments<<<bins,threads>>>(grid.view(),u.data(),flux.data(),stress.data(),
                                        q.data(),10.,1.,load.data(),1,rows.data());
    meanMoments<<<blocks(bins),threads>>>(rows.data(),bins,3);
    auto data=rows.download();
    constexpr double fractions[]={0.,1./32,1./16,1./8,1./4,3./4};
    for(int i=0;i<bins;i++) {
        auto r=data[i];
        if(i<extraPlanes)closeTo(r.y,fractions[i]*data[extraPlanes+2].y,1.e-13,"probe distance");
        else closeTo(r.p,r.y,1.e-13,"pressure ordinate");
        double a=i==0?.2:r.y*(2.-r.y),b=i==0?0.:r.y*r.y;
        if(l.cubicNormal) {
            if(i<extraPlanes)b*=2.-fractions[i];
            if(i==extraPlanes+1)b*=1.5;
        }
        closeTo(r.area,1.,1.e-13,"Gauss area");
        closeTo(r.u,a/9,1.e-13,"Gauss mean");
        closeTo(r.v,b/9,1.e-13,"Gauss reflection");
        closeTo(r.uu,a*a/25,1.e-13,"Gauss uu");
        closeTo(r.vv,b*b/25,1.e-13,"Gauss vv");
        closeTo(r.ww,4*a*a/25,1.e-13,"Gauss ww");
        closeTo(r.uv,a*b/25,1.e-13,"Gauss uv");
    }
}
void check(Layout l) {
    constexpr double dt=1.e-6;
    // A constant normal body force is exactly balanced by p=0.75*y+C.
    Solver<double> flow(l,{.5,.5,{1.,.75,0.},dt});
    gpu::DeviceArray<Point> u(l.count()*nodes),wall(l.wallNodes());
    poiseuille<<<blocks(int(u.size())),threads>>>(flow.mesh(),u.data());
    flow.initialize(u.data());
    Statistics stats(l);
    auto initial=stats.report(flow,0.);
    closeTo(initial.bulk,2./3,2.e-13,"initial integral");
    double worst=0,pressure=0;
    for(int n:{3,2}) {
        for(int k=0;k<n;k++) {
            flow.advance(1,{wall.data(),wall.size()});
            auto load=wall.download();
            for(int i=0;i<l.wallNodes();i++) {
                closeTo(load[i].x/dt,1.,1.e-10,"Poiseuille traction");
                closeTo(load[i].z/dt,0.,1.e-10,"spurious spanwise traction");
                if(i>=l.wallNodes()/2)continue;
                // Opposite wall normals cancel the single pressure gauge.
                double sum=(load[i].y+load[i+l.wallNodes()/2].y)/dt;
                closeTo(sum,1.5,1.e-10,"hydrostatic pressure difference");
                pressure=std::max(pressure,std::abs(sum-1.5));
            }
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
            closeTo(a.vv,0.,1.e-22,"hydrostatic velocity");
            closeTo(a.viscous,1.-a.y,2.e-12,"reflected shear");
            closeTo(a.sgs,0.,1.e-13,"spurious SGS");
            closeTo(a.uv,0.,1.e-13,"spurious Reynolds shear");
            closeTo(a.transport,0.,1.e-13,"spurious transport");
            worst=std::max(worst,std::abs(a.viscous+a.y-1));
        }
        closeTo(rows.front().y,0.,1.e-14,"wall ordinate");
        closeTo(rows.back().y,1.,1.e-14,"centre ordinate");
    }
    std::cout<<"layers="<<l.layers()<<" shear_max="<<worst<<" pressure_jump_max="<<pressure<<'\n';
}
}
int main() {
    std::cout<<std::setprecision(10);
    check({5,3,3,2,2,1.2});
    check({6,8,1,1,3,1.});
    Layout l{3,5,2,2,2,1.2};
    checkMoments(l);
    l.cubicNormal=true;
    checkMoments(l);
    check(l);
}
