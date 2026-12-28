#include "three/surface.cuh"
#include <cub/block/block_reduce.cuh>
#include <MeshIR.hpp>
#include <arborflow/three/solver.cuh>
#include "facet_check.cuh"
#include "trajectory.cuh"
#include <algorithm>
#include <iomanip>
#include <vector>

using namespace arborflow::three;
using arborflow::Dual;
namespace {
struct Patch {
    mesh::Geometry p;
    std::vector<double> mode;
};
Patch foil(Point pivot,int divisions,bool flat) {
    Patch r;
    for(unsigned j=0;j<=unsigned(divisions);j++) {
        double q=2.*j/divisions-1;
        for(double dx:{-.2,.2}) {
            r.p.positions.push_back({pivot.x+dx,pivot.y,pivot.z+.17*q});
            r.mode.push_back(flat?1.:.025*(1.-q*q));
        }
        if(j) {
            unsigned k=2*j-2;
            r.p.triangles.push_back({k,k+2,k+1});
            r.p.triangles.push_back({k+1,k+2,k+3});
        }
    }
    return r;
}
template<class T>
Load load(Solver<T>& q) {
    Load f;
    gpu::check(cudaMemcpy(&f,q.sampleLoad(),sizeof(f),cudaMemcpyDeviceToHost),"load");
    return f;
}
// Reduce before downloading so a long replay needs only one pair
// of perturbed frames and six error statistics per time step.
struct Errors {
    double pp,dp,vv,dv,point,normal;
    int valid;
    __device__ Errors operator+(Errors b) const {
        return {pp+b.pp,dp+b.dp,vv+b.vv,dv+b.dv,
                fmax(point,b.point),fmax(normal,b.normal),valid+b.valid};
    }
};
__global__ void compareSites(int count,double h,const SurfaceSample<Dual>* u,
                             const SurfaceSample<double>* lo,const SurfaceSample<double>* hi,Errors* out) {
    Errors a{};
    for(int k=threadIdx.x;k<count;k+=threads) {
        if(!u[k].valid.v || !lo[k].valid || !hi[k].valid ||
           !u[k].shearValid.v || !lo[k].shearValid || !hi[k].shearValid) continue;
        double p=(hi[k].pressure-lo[k].pressure)/(2*h);
        double e=p-u[k].pressure.d;
        a.pp+=p*p;
        a.dp+=e*e;
        bool valid=true;
        for(int j=0;j<3;j++) {
            double v=(hi[k].shear[j]-lo[k].shear[j])/(2*h);
            double w=v-u[k].shear[j].d;
            a.vv+=v*v;
            a.dv+=w*w;
            double dx=(hi[k].point[j]-lo[k].point[j])/(2*h)-u[k].point[j].d;
            double dn=(hi[k].normal[j]-lo[k].normal[j])/(2*h)-u[k].normal[j].d;
            valid&=isfinite(dx) && isfinite(dn);
            a.point=fmax(a.point,fabs(dx));
            a.normal=fmax(a.normal,fabs(dn));
        }
        a.valid+=valid;
    }
    using Sum=cub::BlockReduce<Errors,threads>;
    __shared__ typename Sum::TempStorage storage;
    auto total=Sum(storage).Sum(a);
    if(!threadIdx.x) *out=total;
}
// Same posed V, obtained either by bending a flat strip or supplied
// as an existing crease. Only the bent strip uses the compact
// distance correction and a continuous direction between projections.
auto fold(bool sharp,double amplitude) {
    Options o;
    o.membrane=o.membraneShift=true;
    o.body.origin={.5,.5,.5};
    o.body.speed=o.body.heave=o.body.spin=o.body.stretch=0.;
    o.body.bend={amplitude,1.};
    auto wall=foil(o.body.origin,2,false);
    if(sharp) for(size_t i=0;i<wall.mode.size();i++) {
        wall.p.positions[i].y+=.34*wall.mode[i];
        wall.mode[i]=0;
    }
    MovingSurface model(o,wall.p,wall.mode);
    gpu::DeviceArray<Frame> frame(1);
    gpu::DeviceArray<int> step(1);
    int i=1;
    step.upload(&i,1);
    setFrame(o.body,step.data(),.25,frame.data());
    model.pose(frame.data(),false);
    // The last two probes are exactly at a face/edge and an
    // edge/endpoint projection transition in material coordinates.
    std::vector<Cell> centers{{{.5,.4685,.4999},.0002},{{.71,.4685,.4999},.0002},
                              {{.5,.5485,.502},.0002},{{.71,.54,.328},.0002}};
    gpu::DeviceArray<Cell> cells;
    cells.upload(centers);
    Grid g{};
    g.cells=cells.data();
    g.count=int(centers.size());
    g.locations=g.count*nodes;
    gpu::DeviceArray<Boundary<Dual>> b(g.locations);
    model.measure(g,frame.data(),.5/32,b.data());
    return b.download();
}
void creaseTest() {
    constexpr double h=1.e-6,slope=.05;
    auto a=fold(false,.34),b=fold(true,.34),l=fold(false,.34-h),r=fold(false,.34+h);
    double exact=(.04-.0001*slope)/sqrt(1+slope*slope)-membraneOffset(.5/32);
    double mid=.04/sqrt(1+slope*slope);
    double width=.5*mid*slope*slope/(1+slope*slope);
    double t=.0002*slope/(sqrt(1+slope*slope)*width);
    double correction=width*std::pow(1-t,3)*(3+t)/16;
    closeTo(a[0].distance.v,exact-correction,2.e-14,"bent strip kernel distance");
    closeTo(a[9].distance.v,mid-3*width/16-membraneOffset(.5/32),2.e-14,"center distance");
    closeTo(a[0].distance.d,(r[0].distance.v-l[0].distance.v)/(2*h),1.e-9,
            "bent strip distance tangent");
    closeTo(b[0].distance.v,exact,2.e-14,"original crease distance");
    closeTo(b[0].normal.z.v,slope/sqrt(1+slope*slope),2.e-13,"sharp crease normal");
    require(a[0].normal.z.v>0 && a[0].normal.z.v<.5*b[0].normal.z.v,"bend regularization");
    closeTo(a[0].normal.z.v,-a[18].normal.z.v,2.e-12,"symmetric projections");
    closeTo(a[9].normal.z.v,0.,2.e-13,"center normal");
    closeTo(a[nodes+9].normal.z.v,0.,2.e-13,"open fan");
    closeTo(a[nodes+9].normal.z.d,0.,2.e-13,"open fan tangent");
    require(a[nodes].normal.z.v>0 && a[nodes].normal.z.v<.5*b[nodes].normal.z.v,
            "two incident rim edges");
    closeTo(a[nodes].normal.z.d,(r[nodes].normal.z.v-l[nodes].normal.z.v)/(2*h),
            1.e-7,"free edge normal tangent");
    closeTo(a[0].normal.z.d,(r[0].normal.z.v-l[0].normal.z.v)/(2*h),1.e-7,"bend normal tangent");
    double length=sqrt(.01*.01+.04*.04+.002*.002);
    double change=slope*slope/(1+slope*slope);
    double shift=3./16*.001*length*sqrt(change/(change+16.e-6));
    double z=(-.002-shift/sqrt(1+slope*slope))/hypot(length,shift);
    closeTo(a[3*nodes].normal.z.v,z,1.e-12,"endpoint transition");
    closeTo(a[3*nodes].distance.v,length-membraneOffset(.5/32),1.e-14,"endpoint distance");
    for(int i:{2*nodes,3*nodes})
        closeTo(a[i].normal.z.d,(r[i].normal.z.v-l[i].normal.z.v)/(2*h),1.e-7,
                "transition derivative");
}
void translation() {
    constexpr int n=32;
    Options o;
    o.grid={n/4,3,3};
    o.membrane=o.membraneShift=o.membraneMoment=true;
    o.body.origin={.475,.49375,.5};
    o.body.speed=.15;
    o.body.heave={.015,1.};
    o.body.spin=o.body.stretch=0.;
    o.viscosity=.0002; o.dt=.0008; o.probeGap=2.5;
    auto wall=foil(o.body.origin,8,true);
    DifferentiableFlow a(o,wall.p);
    o.body.bend=o.body.heave;
    o.body.heave=0.;
    DifferentiableFlow b(o,wall.p,nullptr,wall.mode);
    a.advance(40); b.advance(40);
    auto x=a.report(),y=b.report();
    std::cout<<"translation "<<x.leaves<<' '<<y.leaves<<" dE="<<x.energy.v-y.energy.v
        <<" d2E="<<x.energy.d-y.energy.d<<" div="<<x.fluxDivergence<<','<<y.fluxDivergence<<"\n";
    require(x.finite && y.finite && !x.pressure.failures && !y.pressure.failures && x.leaves==y.leaves,
            "uniform-mode translation");
    closeTo(x.energy.v,y.energy.v,1.e-12,"sheet translation energy");
    closeTo(x.energy.d,y.energy.d,1.e-10,"sheet translation derivative");
    auto f=readIntegral(a),g=readIntegral(b);
    require(f.valid && g.valid,"uniform-mode coverage");
    for(int j=0;j<3;j++) {
        closeTo(f.pressureForce[j].v,g.pressureForce[j].v,1.e-9,"translated pressure");
        closeTo(f.pressureForce[j].d,g.pressureForce[j].d,1.e-7,"translated pressure derivative");
        closeTo(f.viscousForce[j].v,g.viscousForce[j].v,1.e-10,"translated shear");
        closeTo(f.viscousForce[j].d,g.viscousForce[j].d,1.e-8,"translated shear derivative");
    }
}
void bend(int n,int steps,int div,double h,bool match) {
    constexpr double amplitude=.85,gap=2.5;
    bool band=false;
#ifdef ARBORFLOW_CHECK_BAND
    band=true;
#endif
    Options o;
    o.grid={n/4,3,band?2u:3u};
    o.membrane=o.membraneShift=true;
    o.membraneMoment=match;
    o.wallBand=band;
    o.periodicSurface=true;
    o.commutingTransfer=o.smoothUpwind=true;
    o.body.origin={.975,.49375,.5};
    o.body.speed=1.2;
    o.body.heave=.013;
    o.body.spin=.83;
    o.body.stretch=0.;
    o.body.bend={amplitude,1.};
    o.viscosity=.0000625; o.dt=.0006; o.probeGap=gap;
    auto wall=foil(o.body.origin,div,false);
    // Effective-wall kinematics do not specify how a deforming
    // numerical offset moves. Keep that configuration unavailable.
    auto bad=o;
    bad.membraneMoment=bad.membraneShift=false;
    bool rejected=false;
    try { Flow invalid(bad,wall.p,nullptr,wall.mode); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"bending needs physical mid-surface reconstruction");
    DifferentiableFlow a(o,wall.p,nullptr,wall.mode);
    o.body.bend=amplitude-h;
    Flow lower(o,wall.p,nullptr,wall.mode);
    o.body.bend=amplitude+h;
    Flow upper(o,wall.p,nullptr,wall.mode);
    gpu::DeviceArray<int> mismatch(1);
    mismatch.fillBytes(0);
    std::vector<SurfaceSite> sites;
    for(int j=0;j<int(wall.p.triangles.size());j++)for(double side:{1.,-1.})
        sites.push_back({double(j),.24,.39,side});
    gpu::DeviceArray<SurfaceSite> addr;
    addr.upload(sites);
    int count=int(sites.size());
    gpu::DeviceArray<SurfaceSample<Dual>> central(count);
    gpu::DeviceArray<SurfaceSample<double>> lo(count),hi(count);
    gpu::DeviceArray<Errors> errors(steps);
    a.sampleLoad(); lower.sampleLoad(); upper.sampleLoad();
    for(int i=0;i<=steps;i++) {
        if(i) {
            a.advance(1);lower.advance(1);upper.advance(1);
            a.sampleSurface(addr.data(),count,central.data());
            lower.sampleSurface(addr.data(),count,lo.data());
            upper.sampleSurface(addr.data(),count,hi.data());
            compareSites<<<1,threads>>>(count,h,central.data(),lo.data(),hi.data(),errors.data()+i-1);
            gpu::check(cudaGetLastError(),"check paired wall observations");
        }
        auto g=a.grid();
        for(auto b:{lower.grid(),upper.grid()})
            compareTopology<<<blocks(g.count),threads>>>(g,b,i,mismatch.data());
    }
    require(!mismatch.download()[0],"bend amplitude perturbation changed the tree");
    auto f=a.report(),l=lower.report(),r=upper.report();
    for(auto w:{f,l,r}) require(w.changes>0 && w.finite && !w.pressure.failures &&
                               w.fluxDivergence<1.e-7,"moving membrane trajectory");
    double ef=(r.energy.v-l.energy.v)/(2*h);
    auto F=load(a),L=load(lower),R=load(upper);
    require(F.valid && L.valid && R.valid && F.fluidVolume.v==1.,"deforming zero-volume sheet");
    double err=0.,norm=0;
    for(int j=0;j<3;j++) {
        double v=(R.force[j].v-L.force[j].v)/(2*h);
        err+=std::pow(v-F.force[j].d,2);norm+=v*v;
    }
    double pp=0.,dp=0.,vv=0.,dv=0.,pt=0.,dn=0.,maxP=0.,maxV=0.;
    int worstP=0,worstV=0;
    auto history=errors.download();
    for(int i=0;i<steps;i++) {
        const auto& e=history[i];
        require(e.valid==count,"two-sided material stress");
        double rp=sqrt(e.dp/e.pp),rv=sqrt(e.dv/e.vv);
        require(std::isfinite(rp) && std::isfinite(rv),"non-finite wall derivative error");
        if(rp>maxP) {maxP=rp;worstP=i+1;}
        if(rv>maxV) {maxV=rv;worstV=i+1;}
        pp+=e.pp;dp+=e.dp;vv+=e.vv;dv+=e.dv;
        pt=std::max(pt,e.point);dn=std::max(dn,e.normal);
    }
    std::cout<<"moving n="<<n<<" steps="<<steps<<" sectors="<<div<<" compensated="<<match<<" band="<<band
        <<" h="<<h<<" gap="<<gap<<" bend="<<amplitude<<" leaves="<<f.leaves<<" changes="<<f.changes
        <<" failures="<<f.pressure.failures<<" div="<<f.fluxDivergence<<" dE="<<f.energy.d<<" Efd="<<std::abs(ef/f.energy.d-1.)
        <<" forcefd="<<sqrt(err/norm)<<" nvalid="<<count<<" pfd="<<sqrt(dp/pp)<<" vfd="<<sqrt(dv/vv)
        <<" peak_p="<<maxP<<" at="<<worstP<<" peak_v="<<maxV<<" at="<<worstV
        <<" dx="<<pt<<" dn="<<dn<<'\n';
    require(std::abs(ef/f.energy.d-1.)<1.e-4 && sqrt(err/norm)<1.e-4,"energy or force tangent");
    require(maxP<1.e-4 && maxV<1.e-4,"pressure or shear tangent");
    require(pt<1.e-8 && dn<1.e-7,"material point or normal derivative");
    checkIntegral(readIntegral(a),readIntegral(lower),readIntegral(upper),h);
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(11);
    if(argc==1) {
        creaseTest();
        translation();
        bend(32,80,12,1.e-6,true);
        bend(32,20,8,3.e-6,false);
        return 0;
    }
    require(argc==5,"usage: test_3d_flexible_sheet [n steps strips perturbation]");
    int n=std::stoi(argv[1]),steps=std::stoi(argv[2]),strips=std::stoi(argv[3]);
    double h=std::stod(argv[4]);
    require(n>=24 && n%4==0 && steps>0 && strips>=2 && h>0,"invalid test size or step");
    bend(n,steps,strips,h,true);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 1;
}
