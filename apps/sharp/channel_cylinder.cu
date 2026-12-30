#include "cylinder_wake.cuh"
#include "number.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace cylinder {
namespace {
constexpr int stations=720;
struct Options {
    int rows=4,levels=1,steps=100,report=100,wallReports=1;
    double dt=.0002,re=20.,depth=.017,threshold=.35,stageAtol=1.e-12;
    std::string history,wall;
    bool recovery=true,predict=true,rotating=false;
    RingBand band=RingBand::Quadratic;
    Penalty penalty=Penalty::Area;
};
struct Trace {
    double pressure,shear,weight,x,y,cp,cf;
    int before,after;
};
struct Monitor {
    Point force,reaction;
    double mass,inlet,energy,delta,dp;
    int invalid;
};

// Select the adjoining leaf by the angular one-sided limit. At a
// Cartesian tangent the second derivative decides ownership. The field
// itself is always evaluated on the true circle, not at the query offset.
__device__ Trace trace(octree::OcTreeDeviceView tree,Coupling<double> op,const Field<double>* field,
                       const double* p,double theta,int side) {
    double x=cos(theta),y=sin(theta),a=cx+radius*x,b=cy+radius*y;
    double dx=fabs(y)<1.e-13 ? -x:-side*y,dy=fabs(x)<1.e-13 ? -y:side*x;
    double u=a+copysign(32.*DBL_EPSILON,dx),v=b+copysign(32.*DBL_EPSILON,dy);
    Trace out{};
    auto& s=op.space;
    auto& mesh=s.domain.mesh;
    double z=tree.grid.origin[2];
    Point normal{x,y,0.},tangent{-y,x,0.};
    while(z<tree.grid.upper[2]) {
        unsigned j=octree::locateLeaf(tree,{u,v,z});
        if(j>=tree.count)return {};
        auto box=octree::cellBox(tree.grid,tree.codes[j],tree.levels[j]);
        int start=mesh.leafStart[j];
        if(start==mesh.leafStart[j+1] || mesh.cells[start].layer!=0 || box.hi[2]<=z)return {};
        int c=s.domain.group[start];
        if(z==tree.grid.origin[2])out.before=c;
        auto& m=s.mass[c];
        if(m.wall!=-1)return {};
        auto slope=curvature(op,c,p);
        auto pivot=m.chart.local(s.domain.groups[c].centre);
        double h=box.hi[2]-z;
        for(int l=0;l<2;l++) {
            auto xi=m.chart.local({a,b,z+h*(l?.7886751345948129:.21132486540518713)});
            auto sample=evaluate(field[c],xi,m.chart.grad,false);
            out.pressure+=.5*h*pressureValue(p+c*np,xi,slope,pivot);
            auto normalDerivative=sample.grad.col[0]*normal.x+sample.grad.col[1]*normal.y;
            out.shear+=.5*h*viscosity*dot(normalDerivative,tangent);
        }
        out.weight+=h;
        z=box.hi[2];
    }
    out.pressure/=out.weight;out.shear/=out.weight;
    return out;
}

__global__ void sampleWall(octree::OcTreeDeviceView tree,Coupling<double> op,const Field<double>* field,
                           const double* p,double q,Trace* wall) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=stations)return;
    double angle=2.*pi*i/stations;
    auto a=trace(tree,op,field,p,angle,-1),b=trace(tree,op,field,p,angle,1);
    double pressure=.5*(a.pressure+b.pressure),stress=.5*(a.shear+b.shear);
    wall[i]={pressure,stress,.5*(a.weight+b.weight),cx+radius*cos(angle),cy+radius*sin(angle),
             pressure/q,stress/q,a.before,b.before};
}

__global__ void monitor(Partition<double> m,const FaceLoad<double>* loads,const Balance<double>* balance,
                        const Exchange<double>* flux,const Point* u,Point* last,const Trace* wall,
                        double scale,Monitor* result) {
    int i=threadIdx.x;
    Monitor r{};
    for(int k=i;k<stations;k+=threads)
        if(fabs(wall[k].weight-span)>1.e-12 || !isfinite(wall[k].cp+wall[k].cf))r.invalid=1;
    for(int k=i;k<m.mesh.faceCount;k+=threads) {
        auto type=m.mesh.faces[k].boundary;
        if(type==Boundary::Interior)continue;
        if(type==Boundary::Lower)r.force=r.force+loads[k].flux;
        r.mass+=flux[k].mass;
        if(type==Boundary::Box)r.inlet+=flux[k].mass;
    }
    for(int k=i;k<m.count;k+=threads)if(m.groups[k].wall)r.reaction=r.reaction+balance[k].reaction();
    for(int k=i;k<m.count*nodes;k+=threads) {
        auto d=u[k]-last[k];
        r.energy+=dot(u[k],u[k]);r.delta+=dot(d,d);
        last[k]=u[k];
    }
    __shared__ Monitor tmp[threads];
    tmp[i]=r;
    for(int n=threads/2;n;n/=2) {
        __syncthreads();
        if(i<n) {
            auto b=tmp[i+n];
            r.mass+=b.mass;r.inlet+=b.inlet;r.energy+=b.energy;r.delta+=b.delta;
            r.force=r.force+b.force;r.reaction=r.reaction+b.reaction;
            r.invalid|=b.invalid;
            tmp[i]=r;
        }
    }
    if(!i) {
        r.dp=wall[stations/2].pressure-wall[0].pressure;
        r.force=r.force*scale;r.reaction=r.reaction*scale;
        r.delta=sqrt(r.delta/r.energy);r.energy*=.5;
        *result=r;
    }
}

void run(Options o) {
    if(o.rows<2 || o.rows>2048 || o.levels<0 || o.levels>6 || o.steps<=0 || o.report<=0 ||
       o.steps%o.report || o.wallReports<1 || o.wallReports>o.steps/o.report ||
       (o.wallReports>1 && o.wall.empty()) || !(o.dt>0. && o.re>0. && o.depth>0. && o.depth<.06 &&
                           std::isfinite(o.steps*o.dt+o.re)) ||
       (!o.history.empty() && !o.wall.empty() &&
        (std::filesystem::weakly_canonical(o.history)==std::filesystem::weakly_canonical(o.wall) ||
        (std::filesystem::exists(o.history) && std::filesystem::exists(o.wall) &&
         std::filesystem::equivalent(o.history,o.wall)))))
        throw std::invalid_argument("invalid cylinder configuration");
    double U=o.re*viscosity/(2.*radius);
    double q=.5*U*U,scale=1./(span*2.*radius*q);
    Domain<double> grid(o.rows,o.levels,{radius,radius+o.depth,radius+2.*o.depth,3.},o.threshold,
                        o.recovery,o.rotating,o.band);
    auto& op=grid.op;
    auto& m=op.space.domain;
    auto tree=grid.tree.deviceView();
    Advance<double> flow(op,{viscosity,0.,Diffusion::Laplace,o.penalty});
    flow.setStageAbsoluteTolerance(o.stageAtol);
    if(o.predict)flow.enablePressurePrediction();
    Inlet<double> problem{1.5*U,radius};
    flow.initialize(problem,0.);
    Loads<double> loads;
    gpu::DeviceArray<Point> previous(m.count*nodes);
    gpu::DeviceArray<Monitor> status(1);
    gpu::DeviceArray<Trace> wall(stations);
    gpu::DeviceArray<WakePoint> line(probes);
    gpu::DeviceArray<Wake> wake(1);
    gpu::DeviceArray<Field<double>> field(m.count);
    gpu::check(cudaMemcpy(previous.data(),flow.velocity(),previous.size()*sizeof(Point),cudaMemcpyDeviceToDevice),
               "save previous cylinder state");
    std::ofstream file,profile;
    if(!o.history.empty()) {
        file.exceptions(std::ios::badbit|std::ios::failbit);
        file.open(o.history);
    }
    auto& out=o.history.empty()?std::cout:file;
    std::cout<<std::unitbuf<<std::setprecision(11)<<"re="<<o.re<<" roots="<<tree.grid.rootCount[0]<<"x"
             <<tree.grid.rootCount[1]<<"x"<<tree.grid.rootCount[2]<<" leaves="<<tree.count
             <<" groups="<<m.count<<" wall_depth="<<o.depth<<" support="<<o.threshold
             <<" recovery="<<o.recovery<<" predict="<<o.predict<<" rotating="<<o.rotating
             <<" cubic_band="<<(o.band==RingBand::TangentialCubic)
             <<" trace_penalty="<<(o.penalty==Penalty::Trace)<<" stage_atol="<<o.stageAtol<<" dt="<<o.dt<<'\n';
    out<<"step,time,cd,cl,dp,cd_reaction,cl_reaction,inflow,net_flux,relative_change,energy,iterations,ms_step,"
         "stage_iterations,predicted_stages,wake_length,wake_pockets,wake_group_change,wake_du,probe_v\n"
       <<std::setprecision(16);
    double elapsed=0.;
    for(int start=0;start<o.steps;start+=o.report) {
        using Clock=std::chrono::steady_clock;
        auto t0=Clock::now();
        double iterations=0.,accepted=0.;
        for(int j=start;j<start+o.report;j++) {
            flow.step(problem,o.dt*j,o.dt);
            iterations+=flow.stageIterations();
            accepted+=flow.predictedStages();
        }
        gpu::check(cudaDeviceSynchronize(),"advance channel cylinder");
        elapsed+=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
        int i=start+o.report;
        auto p=flow.pressure(problem,i*o.dt,&loads);
        reconstruct(op.space,flow.velocity(),field.data());
        sampleWall<<<blocks(stations),threads>>>(tree,op,field.data(),p,q,wall.data());
        centreline<<<blocks(probes),threads>>>(tree,op.space,field.data(),grid.radiusTable.data(),
                                               int(grid.radiusTable.size())-1,line.data());
        measureWake<<<1,threads>>>(line.data(),wake.data());
        monitor<<<1,threads>>>(m,loads.faces(),loads.cells(),flow.exchanges(),flow.velocity(),
                               previous.data(),wall.data(),scale,status.data());
        auto v=status.download()[0];
        auto w=wake.download()[0];
        if(w.pockets<0)throw std::runtime_error("invalid centreline sample");
        if(v.invalid)throw std::runtime_error("wall trace has incomplete coverage");
        if(!std::isfinite(v.energy+v.delta+v.force.x+v.force.y+v.mass+v.reaction.x+v.reaction.y) || fabs(v.mass)>1.e-8 ||
           fabs(v.inlet+height*span*U)>1.e-9)throw std::runtime_error("invalid channel cylinder state");
        out<<i<<','<<i*o.dt<<','<<v.force.x<<','<<v.force.y<<','
           <<v.dp<<','<<v.reaction.x<<','<<v.reaction.y
           <<','<<-v.inlet<<','<<v.mass<<','<<v.delta<<','<<v.energy<<','<<flow.stats().steps
           <<','<<elapsed/i<<','<<iterations/o.report<<','<<accepted/o.report
           <<','<<w.length<<','<<w.pockets<<','<<w.crossesGroup<<','<<w.jump<<','<<w.probeV<<'\n';
        out.flush();
        if(!o.wall.empty() && i>o.steps-o.wallReports*o.report) {
            auto f=wall.download();
            if(!profile.is_open()) {
                profile.exceptions(std::ios::badbit|std::ios::failbit);
                profile.open(o.wall);
                if(o.wallReports>1)profile<<"step,time,";
                profile<<"theta_deg,x,y,p,cp_outlet,cf_ccw,group_before,group_after\n"<<std::setprecision(16);
            }
            for(int j=0;j<stations;j++) {
                if(o.wallReports>1)profile<<i<<','<<i*o.dt<<',';
                profile<<j*360./stations<<','<<f[j].x<<','<<f[j].y<<','
                       <<f[j].pressure<<','<<f[j].cp<<','<<f[j].cf<<','
                       <<f[j].before<<','<<f[j].after<<'\n';
            }
            profile.flush();
        }
    }
}
}
} // namespace cylinder

int main(int argc,char** argv) try {
    cylinder::Options o;
    for(int i=1;i<argc;i++) {
        std::string_view name=argv[i];
        if(name=="--q1") {o.recovery=false;continue;}
        if(name=="--cold") {o.predict=false;continue;}
        if(name=="--rotating-basis") {o.rotating=true;continue;}
        if(name=="--cubic-band") {o.band=cylinder::RingBand::TangentialCubic;continue;}
        if(name=="--trace-penalty") {o.penalty=cylinder::Penalty::Trace;continue;}
        if(name=="--help") {
            std::cout<<"arborflow_cylinder [--re UmeanD/nu] [--rows N] [--levels N] [--depth D] [--support S] "
                       "[--dt T] [--steps N] [--report N] [--history FILE] [--wall FILE] [--q1] [--cold] "
                       "[--rotating-basis] [--cubic-band] [--trace-penalty] [--stage-atol X] [--wall-reports N]\n";
            return 0;
        }
        if(++i>=argc)throw std::invalid_argument("missing option value");
        if(name=="--rows")o.rows=cli::number<int>(argv[i]);
        else if(name=="--levels")o.levels=cli::number<int>(argv[i]);
        else if(name=="--steps")o.steps=cli::number<int>(argv[i]);
        else if(name=="--report")o.report=cli::number<int>(argv[i]);
        else if(name=="--wall-reports")o.wallReports=cli::number<int>(argv[i]);
        else if(name=="--re")o.re=cli::number<double>(argv[i]);
        else if(name=="--dt")o.dt=cli::number<double>(argv[i]);
        else if(name=="--depth")o.depth=cli::number<double>(argv[i]);
        else if(name=="--support")o.threshold=cli::number<double>(argv[i]);
        else if(name=="--stage-atol")o.stageAtol=cli::number<double>(argv[i]);
        else if(name=="--history")o.history=argv[i];
        else if(name=="--wall")o.wall=argv[i];
        else throw std::invalid_argument("unknown cylinder option");
    }
    cylinder::run(o);
} catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n';return 1;
}
