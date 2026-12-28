#include <arborflow/three/solver.cuh>
#include "three/sample.cuh"
#include "check.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <cub/block/block_reduce.cuh>
#include <iomanip>

using namespace arborflow::three;

namespace {
// Impulsive start of a disk of radius R in initially quiescent fluid.
// The reference solution is for a circular edge in an infinite domain.
// Use the solver's actual polygon and periodic box, and study both errors.
constexpr int radial=128,azimuthal=64,count=radial*azimuthal;
constexpr int innerRings=int(.64*radial+.5);
struct Disk {
    Point x;
    double radius,c,s;
    __host__ __device__ Point point(double r,double a,double d=0) const {
        return {x.x+c*d-s*r*cos(a),x.y+s*d+c*r*cos(a),x.z+r*sin(a)};
    }
    mesh::Geometry triangulate(unsigned edges) const {
        mesh::Geometry g;
        g.positions.push_back({x.x,x.y,x.z});
        for(unsigned i=0;i<edges;i++) {
            auto p=point(radius,2*pi*i/edges);
            g.positions.push_back({p.x,p.y,p.z});
            g.triangles.push_back({0,i+1,(i+1)%edges+1});
        }
        return g;
    }
};

__global__ void sites(Disk disk,double dt,double offset,PressureSite<double>* p) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=2*count) return;
    int j=i%count,sign=i<count ? 1 : -1;
    // Uniform in r^2 so every pressure sample has the same area weight.
    double r=disk.radius*sqrt((j/azimuthal+.5)/radial);
    double a=2*pi*(j%azimuthal+.5)/azimuthal;
    p[i]={disk.point(r,a,sign*offset),{sign*disk.c,sign*disk.s,0},-sign/dt};
}

struct Norm {
    double pressure,sq,core,rim,ref,refCore,refRim,normal,coreMax,coreNormal,rimNormal;
    int hits;
    __device__ Norm operator+(const Norm& b) const {
        return {pressure+b.pressure,sq+b.sq,core+b.core,rim+b.rim,ref+b.ref,
                refCore+b.refCore,refRim+b.refRim,normal+b.normal,fmax(coreMax,b.coreMax),coreNormal+b.coreNormal,rimNormal+b.rimNormal,hits+b.hits};
    }
};

__global__ void integrate(Disk disk,double dt,const PressureTrace<double>* p,
                          const Point* flux,Grid g,Norm* out) {
    using Sum=cub::BlockReduce<Norm,threads>;
    __shared__ typename Sum::TempStorage temp;
    Norm a{};
    for(int i=blockIdx.x*azimuthal+threadIdx.x;i<(blockIdx.x+1)*azimuthal;i+=threads) {
        if(!p[i].valid || !p[i+count].valid) continue;
        double u=(i/azimuthal+.5)/radial;
        double exact=4*disk.radius*sqrt(1-u)/pi;
        double v=dt*(p[i].pressure-p[i+count].pressure);
        double error=(v-exact)*(v-exact);
        ++a.hits;
        a.pressure+=v;
        a.sq+=error;
        a.ref+=exact*exact;
        if(u<=.64) {
            a.core+=error;
            a.refCore+=exact*exact;
            a.coreMax=fmax(a.coreMax,fabs(v/exact-1));
        } else {
            a.rim+=error;
            a.refRim+=exact*exact;
        }
        auto point=disk.point(disk.radius*sqrt(u),2*pi*(i%azimuthal+.5)/azimuthal);
        unsigned m=g.roots<<(g.unitLevel-1);
        auto cell=octree::findLeaf(g.codes,g.count,morton::encode(unsigned(m*point.x),unsigned(m*point.y),unsigned(m*point.z)));
        auto s=(point-g.cells[cell].lo)*(1./g.cells[cell].h);
        auto q=evaluateQ2(flux+nodes*cell,s);
        double leak=disk.c*q.x+disk.s*q.y-1;
        a.normal+=leak*leak;
        if(u<=.64) a.coreNormal+=leak*leak;
        else a.rimNormal+=leak*leak;
    }
    auto total=Sum(temp).Sum(a);
    if(!threadIdx.x) out[blockIdx.x]=total;
}

__global__ void sumRings(Norm* rows) {
    using Sum=cub::BlockReduce<Norm,radial>;
    __shared__ typename Sum::TempStorage temp;
    auto a=Sum(temp).Sum(rows[threadIdx.x]);
    if(!threadIdx.x) rows[radial]=a;
}
struct Error { double momentum,pressure,normal,impulse,quadrature; };

Error trial(int mode,int roots,int level,double radius,double theta,double phase,unsigned edges,unsigned layers,const char* path=nullptr) {
    int n=roots<<(level-1);
    double h=1./n;
    require(radius+h*(std::max(fabs(phase),.23)+2)<.5,"disk needs an unwrapped neighborhood");
    Disk disk{{.5+phase*h,.5+.13*h,.5-.23*h},radius,cos(theta),sin(theta)};
    Options o;
    o.grid={roots,level,layers};
    o.body.origin=disk.x;
    o.membrane=true;
    o.membraneShift=mode>=1;
    o.membraneMoment=mode==2;
    o.probeGap=2.5;
    o.body.speed=disk.c;
    o.body.heave=disk.s/(2*pi);
    o.body.stretch=o.body.spin=0.;
    o.viscosity=o.wale=0.;
    o.pressure.tolerance=1.e-12;
    Flow flow(o,disk.triangulate(edges));
    auto rep=flow.report();
    require(rep.finite && !rep.pressure.failures && rep.fluxDivergence<1.e-7 && rep.mortars,"disk projection");
    Load load;
    gpu::check(cudaMemcpy(&load,flow.sampleLoad(),sizeof(load),cudaMemcpyDeviceToHost),"disk momentum");
    SurfaceLoad<double> integral;
    auto state=flow.surfaceLoad();
    gpu::check(cudaMemcpy(&integral,state.total,sizeof(integral),cudaMemcpyDeviceToHost),"disk impulse");
    double offset=mode==0 ? membraneOffset(.5*h) : 0.;
    gpu::DeviceArray<PressureSite<double>> points(2*count);
    gpu::DeviceArray<PressureTrace<double>> pressure(2*count);
    gpu::DeviceArray<Norm> norm(radial+1);
    sites<<<blocks(2*count),threads>>>(disk,o.dt,offset,points.data());
    flow.sampleWallPressure(points.data(),2*count,pressure.data());
    integrate<<<radial,threads>>>(disk,o.dt,pressure.data(),flow.transportFlux(),flow.grid(),norm.data());
    sumRings<<<1,radial>>>(norm.data());
    auto rows=norm.download();
    auto a=rows.back();
    require(integral.valid && a.hits==count && std::isfinite(a.sq+a.normal),"incomplete disk data");
    if(path) {
        std::ofstream profile;
        profile.exceptions(std::ios::failbit | std::ios::badbit);
        profile.open(path);
        profile<<"r_R,impulse_jump,exact_jump,azimuthal_rms_error,normal_rms\n"<<std::setprecision(15);
        for(int k=0;k<radial;k++) {
            double s=(k+.5)/radial;
            auto& v=rows[k];
            profile<<sqrt(s)<<','<<v.pressure/azimuthal<<','<<4*radius*sqrt(1-s)/pi<<','
                   <<sqrt(v.sq/azimuthal)<<','<<sqrt(v.normal/azimuthal)<<'\n';
        }
    }
    double ref=8.*radius*radius*radius/3.;
    double impulse=-o.dt*(disk.c*integral.pressureForce.x+disk.s*integral.pressureForce.y);
    double m=disk.c*load.fluidMomentum.x.v+disk.s*load.fluidMomentum.y.v;
    double independent=a.pressure/count*pi*radius*radius;
    std::cout<<"mode="<<mode<<" n="<<n<<" R="<<radius<<" Rh="<<radius*n<<" theta="<<theta
             <<" phase="<<phase<<" edges="<<edges<<" layers="<<layers<<" leaves="<<rep.leaves
             <<" coverage="<<integral.coverage<<" points="<<a.hits<<" momentum="<<m/ref
             <<" facet="<<impulse/ref<<" polar="<<independent/ref<<" jump="<<sqrt(a.sq/a.ref)
             <<" core="<<sqrt(a.core/a.refCore)<<" rim="<<sqrt(a.rim/a.refRim)
             <<" core_max="<<a.coreMax<<" normal="<<sqrt(a.normal/count)
             <<" normal_core="<<sqrt(a.coreNormal/(innerRings*azimuthal))<<" normal_rim="<<sqrt(a.rimNormal/((radial-innerRings)*azimuthal))
             <<" weak="<<rep.weakDivergence<<" it="<<rep.pressure.iterations<<std::endl;
    require(std::isfinite(m+impulse+independent),"nonfinite impulse");
    return {fabs(m/ref-1),sqrt(a.sq/a.ref),sqrt(a.normal/count),fabs(impulse/ref-1),fabs(impulse-independent)/ref};
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(11);
    if(argc==1) {
        auto coarse=trial(1,8,5,.0625,.45,.17,128,3);
        auto fine=trial(1,8,6,.0625,.45,.17,128,3);
        require(fine.momentum<coarse.momentum && fine.pressure<coarse.pressure &&
                fine.impulse<coarse.impulse && fine.normal<.005,"disk refinement or motion");
        require(fine.momentum<.60 && fine.pressure<.45 && fine.quadrature<.002,
                "disk impulse or inconsistent pressure quadrature");
        auto matched=trial(2,8,6,.0625,.45,.17,128,3);
        require(matched.momentum<.6*fine.momentum && matched.impulse<.6*fine.impulse &&
                matched.pressure<.65*fine.pressure && matched.normal<.005 && matched.quadrature<.002,
                "membrane pressure moment or leakage");
        return 0;
    }
    int mode=std::stoi(argv[1]);
    int roots=argc>2 ? std::stoi(argv[2]) : 8;
    int level=argc>3 ? std::stoi(argv[3]) : 5;
    double radius=argc>4 ? std::stod(argv[4]) : .0625;
    double theta=argc>5 ? std::stod(argv[5]) : 0;
    double phase=argc>6 ? std::stod(argv[6]) : .17;
    int edges=argc>7 ? std::stoi(argv[7]) : 128;
    int layers=argc>8 ? std::stoi(argv[8]) : 3;
    require(argc<=10 && mode>=0 && mode<=2 && level>=2 && level<=10 && roots>=4 && roots<=128 && radius>0 &&
            radius<.4 && std::isfinite(theta) && fabs(phase)<2 && edges>=96 && edges<=1024 && layers>0,
            "expected mode roots level radius angle phase edges layers [profile]");
    trial(mode,roots,level,radius,theta,phase,edges,layers,argc==10 ? argv[9] : nullptr);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
