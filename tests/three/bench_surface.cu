#include <arborflow/three/solver.cuh>
#include <arborflow/three/surface_input.hpp>
#include "check.hpp"
#include "surface_history.cuh"
#include <DeviceArray.hpp>
#include <iomanip>
#include <iostream>
#include <string>

using namespace arborflow::three;
namespace {
// Integrate one complete window on device. Avoid a host synchronization
// between the physical steps. One missing sample invalidates the window.
__global__ void accumulate(const SurfaceLoad<double>* load,double w,bool first,SurfaceLoad<double>* mean) {
    if(first) {
        *mean={};
        mean->valid=1;
    }
    mean->pressureForce=mean->pressureForce+load->pressureForce*w;
    mean->viscousForce=mean->viscousForce+load->viscousForce*w;
    mean->moment=mean->moment+load->moment*w;
    mean->valid*=load->valid;
}

void compare(const char* file,const char* mode,GridOptions grid,double gap,int steps,bool band,bool history,bool commute) {
    bool moment=std::string(mode)=="--membrane-moment";
    bool shift=moment || std::string(mode)=="--membrane-shift";
    bool sheet=shift || std::string(mode)=="-";
    auto input=readSurface(file,sheet ? nullptr : mode);
    Options o;
    o.grid=grid;
    o.wallBand=band;
    o.commutingTransfer=commute;
    o.membrane=sheet;
    o.membraneShift=shift;
    o.membraneMoment=moment;
    o.probeGap=gap;
    require(steps>=625 && steps%625==0,"use a multiple of 625 steps");
    int window=steps/25;
    o.dt=.25/steps;
    o.viscosity=.0000625;
    o.background.x=.25;
    o.body.origin=sheet ? Point{.475,.49375,.5} : Point{.45,.5,.5};
    o.body.heave=sheet ? .015 : .005;
    o.body.bend=sheet ? 0 : .85;
    o.body.spin=sheet ? .83 : .8;
    o.body.speed=sheet ? .12 : 0.;
    o.body.stretch=sheet ? 0. : .04;
    o.adaptEvery=sheet ? 1 : steps/125;
    o.wakeTolerance=sheet ? 0. : .08;
    Flow flow(o,input.wall,nullptr,input.mode);
    std::cout<<"# sheet="<<sheet<<" n="<<(o.grid.roots<<(o.grid.level-1))<<" layers="<<o.grid.layers
             <<" shift="<<shift<<" moment="<<moment<<" band="<<band<<" commuting="<<commute<<" gap="<<gap<<" dt="<<o.dt<<" steps="<<steps<<" interval="<<(history ? 1 : window)<<'\n';
    if(history) return wall_history::run(flow,int(input.wall.triangles.size()),sheet,steps);
    std::cout<<"time,step,leaves,changes,fx,fy,fz,px,py,pz,vx,vy,vz,mx,my,mz,last_fx,last_fy,last_fz,delta,div\n";
    flow.advance(steps-5*window);
    flow.sampleLoad();
    gpu::DeviceArray<SurfaceLoad<double>> sum(1);
    for(int interval=0;interval<5;interval++) {
        auto current=flow.surfaceLoad();
        for(int j=0;j<=window;j++) {
            if(j) {
                flow.advance(1);
                current=flow.surfaceLoad();
            }
            double w=(j>0 && j<window ? 1. : .5)/window;
            accumulate<<<1,1>>>(current.total,w,j==0,sum.data());
        }
        SurfaceLoad<double> last;
        gpu::check(cudaMemcpy(&last,current.total,sizeof(last),cudaMemcpyDeviceToHost),"end load");
        Load load;
        gpu::check(cudaMemcpy(&load,flow.sampleLoad(),sizeof(load),cudaMemcpyDeviceToHost),"window momentum");
        auto mean=sum.download()[0];
        auto r=flow.report();
        require(load.valid && r.finite && !r.pressure.failures && r.fluxDivergence<1e-7,"invalid flow");
        require(mean.valid,"incomplete stress quadrature");
        closeTo(load.interval,.01,1.e-14,"window length");
        double err=0,norm=0;
        std::cout<<r.time<<','<<r.step<<','<<r.leaves<<','<<r.changes;
        for(int k=0;k<3;k++) {
            double f=load.force[k].v;
            err+=std::pow(f-mean.pressureForce[k]-mean.viscousForce[k],2);
            norm+=f*f;
            std::cout<<','<<f;
        }
        for(auto w:{mean.pressureForce,mean.viscousForce,mean.moment})
            for(int k=0;k<3;k++) std::cout<<','<<w[k];
        for(int k=0;k<3;k++) std::cout<<','<<last.pressureForce[k]+last.viscousForce[k];
        require(norm>0 && std::isfinite(err+norm),"undefined force comparison");
        std::cout<<','<<sqrt(err/norm)<<','<<r.fluxDivergence<<'\n';
    }
}
}

int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(14);
    bool history=false,band=false,commute=false;
    for(int i=8;i<argc;i++) {
        std::string key=argv[i];
        if(key=="--wall-band") band=true;
        else if(key=="--history") history=true;
        else if(key=="--commuting-transfer") commute=true;
        else throw std::invalid_argument("unknown flag "+key);
    }
    if(argc<8)
        throw std::invalid_argument("bench_3d_surface surface [mode|-|--membrane-shift|--membrane-moment] roots level layers gap steps [--wall-band] [--commuting-transfer] [--history]");
    compare(argv[1],argv[2],{std::stoi(argv[3]),std::stoi(argv[4]),unsigned(std::stoul(argv[5]))},
            std::stod(argv[6]),std::stoi(argv[7]),band,history,commute);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
