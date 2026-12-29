#include "planes.cuh"
#include "checkpoint.hpp"
#include "number.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <iomanip>
#include <iostream>

using namespace arborflow::three;
using namespace arborflow::three::resolved;
namespace {
using channel_run::Case;

// Initial perturbations only. Cross-plane modes form a streamfunction,
// the streamwise streaks have no x-dependence, and u=0 at both plates.
// No reference profiles, wall functions or measured friction are read.
__global__ void initial(Mesh m,double centre,Point* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=m.links.count*nodes)return;
    auto p=m.layer(k/nodes).point(k/nodes,k%nodes);
    double x=2*pi*p.x/m.layout.lx,z=2*pi*p.z/m.layout.lz;
    double s=p.y-1.,a=1.-s*s,b=1.-s*s*s*s*s*s;
    Point v{b*(centre+2.*sin(3*z)+sin(2*z+.55)+.5*cos(5*z+.27)),0.,
            b*(1.8*sin(2*x)+.55*cos(4*x+.43))};
    for(int j=0;j<6;j++) {
        double phase=(j%4+1)*x+(j+2)*z+2.3*j;
        v.y+=.65*a*a*cos(phase);
        v.z+=.65*4*s*a*sin(phase)*m.layout.lz/(2*pi*(j+2));
    }
    u[k]=v;
}
void run(const Case& c) {
    if(c.steps<=0 || c.sample<=0 || c.report<=0 || c.steps%c.report || c.report%c.sample)
        throw std::invalid_argument("positive steps and complete sample/report windows required");
    if(!std::isfinite(c.initialCentre))throw std::invalid_argument("nonfinite initial velocity");
    checkPaths(c);
    auto l=c.grid;
    Solver<double> flow(l,{1./c.re,c.cw,{1.,0.,0.},c.dt});
    channel_stats::Statistics stats(l);
    {
        gpu::DeviceArray<Point> seed(l.count()*nodes);
        if(c.restart) {
            int completed=channel_run::load(c,seed);
            flow.restore({seed.data(),seed.size()},completed);
        } else {
            initial<<<blocks(int(seed.size())),threads>>>(flow.mesh(),c.initialCentre,seed.data());
            gpu::check(cudaGetLastError(),"channel initialization");
            flow.initialize(seed.data());
        }
    }
    auto first=stats.report(flow,0.);
    if(c.restart && !(first.wall==0. && first.speed<80. && first.transport<1.e-7 && first.weak<1.e-7 &&
                      std::isfinite(first.bulk+first.energy+first.div)))
        throw std::runtime_error("invalid projected restart state");
    std::ofstream output;
    if(c.history) {
        output.exceptions(std::ios::failbit|std::ios::badbit);
        output.open(c.history);
        output<<"step,t_outer,samples,y_delta,y_plus,u,v,w,uu,vv,ww,uv,viscous_xy,sgs_xy,u_flux_y,load_ratio,bulk_plus,weak_div,flux_div,div_rms\n"<<std::setprecision(16);
    }
    int bins=l.layers()+1+channel_stats::extraPlanes;
    gpu::DeviceArray<channel_stats::Moments> moments;
    gpu::DeviceArray<Point> impulse;
    std::ofstream planes;
    if(c.planes) {
        moments.resizeDiscard(bins);
        impulse.resizeDiscard(l.wallNodes());
        planes.exceptions(std::ios::failbit|std::ios::badbit);
        planes.open(c.planes);
        planes<<"t,bin,y,u,v,w,uu,vv,ww,uv,p,mv,sy,load,fy,area\n"<<std::setprecision(16);
    }
    Layer wall;
    gpu::check(cudaMemcpy(&wall,flow.mesh().layers,sizeof(wall),cudaMemcpyDeviceToHost),"wall pitch");
    std::cout<<std::setprecision(10)<<std::unitbuf<<"Re_tau="<<c.re<<" cw="<<c.cw<<" dt="<<c.dt
             <<" nx="<<l.nx<<" nz="<<l.nz<<" core="<<l.core<<" band="<<l.band<<" pieces="<<l.pieces
             <<" ratio="<<l.ratio<<" lx="<<l.lx<<" lz="<<l.lz<<" leaves="<<l.leaves()
             <<" elements="<<l.count()<<" mortars="<<flow.mesh().links.mortarCount
             <<" dx_plus="<<wall.h.x*c.re*.5<<" dz_plus="<<wall.h.z*c.re*.5
             <<" initial_centre="<<c.initialCentre<<" first_y_plus="<<wall.h.y*c.re*.5<<" bulk0="<<first.bulk
             <<(l.cubicNormal?" wall_normal_basis=constrained_cubic":"")<<'\n';
    using Clock=std::chrono::steady_clock;
    int startStep=flow.step();
    if(startStep)std::cout<<"resumed_step="<<startStep<<'\n';
    auto start=Clock::now();
    while(flow.step()<c.steps) {
        if(c.planes)moments.fillBytes(0);
        for(int k=0;k<c.report/c.sample;k++) {
            flow.advance(c.sample,{impulse.data(),impulse.size()});
            auto stress=stats.collect(flow);
            if(c.planes) {
                channel_stats::sampleMoments<<<bins,threads>>>(flow.mesh(),flow.velocity(),flow.transport(),
                    stress,flow.impulse(),c.re,c.dt,impulse.data(),c.sample,moments.data());
                gpu::check(cudaGetLastError(),"sample channel moments");
            }
        }
        auto a=stats.report(flow,c.dt*c.report);
        auto fields=stats.finish();
        if(c.planes) {
            channel_stats::meanMoments<<<blocks(bins),threads>>>(moments.data(),bins,c.report/c.sample);
            gpu::check(cudaGetLastError(),"average channel moments");
            auto rows=moments.download();
            double roundoff=64*std::numeric_limits<double>::epsilon()*(1.+std::abs(a.bulk))/(c.dt*c.report);
            for(int i=0;i<bins;i++) {
                int bin=i-channel_stats::extraPlanes;
                auto r=rows[i];
                if(!(std::abs(r.area-1.)<1.e-9 && std::isfinite(r.y+r.u+r.v+r.w+r.uu+r.vv+r.ww+
                    r.uv+r.p+r.mv+r.sy+r.load+r.fy)))throw std::runtime_error("invalid Gauss plane");
                if(!bin && (std::abs(r.load-a.drag)>1.e-8+roundoff || std::abs(r.fy)>1.e-8+roundoff))
                    throw std::runtime_error("wall impulse disagrees with momentum balance");
                planes<<flow.time()<<','<<bin<<','<<r.y<<','<<r.u<<','<<r.v<<','<<r.w<<','
                      <<r.uu<<','<<r.vv<<','<<r.ww<<','<<r.uv<<',';
                if(bin>=0)planes<<r.p<<','<<r.mv<<','<<r.sy;
                else planes<<",,";
                if(!bin)planes<<','<<r.load<<','<<r.fy;
                else planes<<",,";
                planes<<','<<r.area<<'\n';
            }
            planes.flush();
        }
        double time=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        std::cout<<"step="<<flow.step()<<" t="<<flow.time()<<" bulk="<<a.bulk<<" energy="<<a.energy
                 <<" wall="<<fields.front().viscous<<" load="<<a.drag<<" max="<<a.speed
                 <<" weak="<<a.weak<<" flux="<<a.transport<<" div="<<a.div
                 <<" CFL="<<a.cfl<<" diff="<<a.diff<<" ms="<<time/(flow.step()-startStep)<<'\n';
        if(!(std::isfinite(a.bulk+a.energy+a.drag+a.div+a.diff) && a.wall==0. && a.speed<80. &&
             a.transport<1.e-7 && a.weak<1.e-7 && std::abs(a.volume/(2*l.lx*l.lz)-1)<1.e-10))
            throw std::runtime_error("invalid resolved channel state");
        for(const auto& v:fields) {
            if(!(std::abs(v.area-1.)<1.e-9 && std::isfinite(v.y+v.u+v.v+v.w+v.uu+v.vv+v.ww+
                     v.uv+v.viscous+v.sgs+v.transport)))
                throw std::runtime_error("invalid plane statistic");
            if(c.history) output<<flow.step()<<','<<flow.time()<<','<<c.report/c.sample<<','<<v.y<<','<<v.y*c.re
              <<','<<v.u<<','<<v.v<<','<<v.w<<','<<v.uu<<','<<v.vv<<','<<v.ww<<','<<v.uv
              <<','<<v.viscous<<','<<v.sgs<<','<<v.transport<<','<<a.drag<<','<<a.bulk
              <<','<<a.weak<<','<<a.transport<<','<<a.div<<'\n';
        }
        if(c.history)output.flush();
        if(c.checkpoint && (!c.saveEvery || flow.step()%c.saveEvery==0 || flow.step()==c.steps))
            channel_run::save(c,flow);
    }
}
}
int main(int argc,char** argv) try {
    Case c;
    for(int i=1;i<argc;i++) {
        std::string_view k=argv[i];
        if(k=="--help") {
            std::cout<<"arborflow_resolved_channel [--nx X --nz Z --core C --band B --pieces P --ratio Q]\n"
                       "  [--lx L --lz W --re-tau Re --cw C --initial-centre U --dt T --steps N]\n"
                       "  [--sample-every S --report-every R --history FILE --planes FILE]\n"
                       "  [--checkpoint FILE --checkpoint-every STEPS --restart FILE] [--cubic-normal]\n"
                       "Use --cubic-normal to constrain normal strain in the first wall element.\n"
                       "Restart uses an absolute final --steps and fresh output files.\n"
                       "Optional planes report Gauss moments, wall probes, pressure and wall impulse.\n"
                       "X,Z are core elements. C,B count roots per half. P normal pieces per fine leaf.\n"
                       "Lengths in half heights, velocities in nominal friction units.\n";
            return 0;
        }
        if(k=="--cubic-normal") {c.grid.cubicNormal=true;continue;}
        if(++i==argc) throw std::invalid_argument("option missing value");
        if(k=="--nx")c.grid.nx=cli::number<int>(argv[i]);
        else if(k=="--nz")c.grid.nz=cli::number<int>(argv[i]);
        else if(k=="--core")c.grid.core=cli::number<int>(argv[i]);
        else if(k=="--band")c.grid.band=cli::number<int>(argv[i]);
        else if(k=="--pieces")c.grid.pieces=cli::number<int>(argv[i]);
        else if(k=="--ratio")c.grid.ratio=cli::number<double>(argv[i]);
        else if(k=="--lx")c.grid.lx=cli::number<double>(argv[i]);
        else if(k=="--lz")c.grid.lz=cli::number<double>(argv[i]);
        else if(k=="--re-tau")c.re=cli::number<double>(argv[i]);
        else if(k=="--cw")c.cw=cli::number<double>(argv[i]);
        else if(k=="--initial-centre")c.initialCentre=cli::number<double>(argv[i]);
        else if(k=="--dt")c.dt=cli::number<double>(argv[i]);
        else if(k=="--steps")c.steps=cli::number<int>(argv[i]);
        else if(k=="--sample-every")c.sample=cli::number<int>(argv[i]);
        else if(k=="--report-every")c.report=cli::number<int>(argv[i]);
        else if(k=="--history")c.history=argv[i];
        else if(k=="--planes")c.planes=argv[i];
        else if(k=="--checkpoint")c.checkpoint=argv[i];
        else if(k=="--checkpoint-every")c.saveEvery=cli::number<int>(argv[i]);
        else if(k=="--restart")c.restart=argv[i];
        else throw std::invalid_argument("unknown resolved channel option");
    }
    run(c);
} catch(const std::exception& e) {
    std::cerr<<"resolved channel: "<<e.what()<<'\n';
    return 1;
}
