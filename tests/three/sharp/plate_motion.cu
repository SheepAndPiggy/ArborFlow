#include "fixture.cuh"
#include "three/sharp/translation.cuh"
#include "check.hpp"
#include <FixedMotion3D.hpp>
#include <RootSpacing.hpp>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <type_traits>

using namespace sharp_test;
using arborflow::Dual;
namespace {
constexpr double initial=.3243,nu=.0014,dt=.0001,head=.73,drive=.8,along=.17;
constexpr double pi2=6.2831853071795864769;

// Plate motion transverse to the chord, with an accelerating periodic
// frame. The two apertures transmit a strictly positive normal flow.
template<class T> struct Flight {
    T amplitude;
    double period;
    int axis;
    T scale=1.;
    __device__ int x() const {return (axis+1)%3;}
    __device__ int y() const {return (axis+2)%3;}
    __device__ Translation<T> pose(double t) const {
        double w=pi2/period;
        Translation<T> p{};
        p.position[y()]=amplitude*(.5-.5*cos(w*t));
        p.velocity[y()]=amplitude*(.5*w*sin(w*t));
        p.acceleration[y()]=amplitude*(.5*w*w*cos(w*t));
        return p;
    }
    __device__ T hat(T a) const {
        T b=1.-4.*a;
        return value(a)<.125 ? 1.-32.*a*a:value(a)<.25?2.*b*b:T(0.);
    }
    __device__ Vec<T> velocity(Vec<T> p,double t) const {
        T s=p[x()]-.5,a=value(s)>0.?s:-s;
        T d=p[y()]-initial,r=value(d)>0.?d:-d;
        auto u=pose(t).velocity;
        if(value(a)>.25)u[y()]=u[y()]+drive*(a-.25)*(a-.25);
        u[axis]=scale*along*hat(a)*r*(1.-r);
        return u;
    }
    __device__ Vec<T> rate(Vec<T>,double t) const {return pose(t).acceleration;}
    __device__ Vec<T> force(Vec<T> p,double t) const {
        T s=p[x()]-.5,a=value(s)>0.?s:-s;
        T d=p[y()]-initial,r=value(d)>0.?d:-d;
        auto f=pose(t).acceleration;
        if(value(a)<.25) {
            f[x()]=scale*(value(s)>0.?-head:head)*((value(d)>0.?1.:-1.)-2.*d);
            f[y()]=f[y()]-2.*scale*head*(.25-a);
            double dd=value(a)<.125?-64.:64.;
            f[axis]=scale*nu*along*(2.*hat(a)-dd*r*(1.-r));
        } else f[y()]=f[y()]-2.*nu*drive;
        return f;
    }
};

template<class T>
__global__ void vertices(Flight<T> data,double t,mesh::Vec3d* out) {
    int i=threadIdx.x;
    if(i>=4)return;
    Point p{};
    p[data.x()]=i==0 || i==3?.25:.75;
    p[data.y()]=initial+value(data.pose(t).position[data.y()]);
    p[data.axis]=i>=2?1.:0.;
    out[i]={p.x,p.y,p.z};
}

template<class T>
__global__ void errors(MovingView<T> view,const Field<T>* field,Flight<T> data,double time,Vec<T>* values) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto& m=view.space.domain;
    if(i>=m.mesh.count)return;
    auto p=m.mesh.cells[i].centre;
    int c=m.group[i];
    auto& a=view.space.mass[c];
    auto v=evaluate(field[c],a.chart.local(p),directions(a.chart,*view.space.frame),a.cubic);
    auto material=p-view.origin->position;
    values[i]=view.velocity(v.u)-data.velocity(material,time);
}

__global__ void changes(mesh3d::LeafMapView3D map,int* count) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=map.oldCount)return;
    auto r=map.newForOld(i);
    if(r.begin>=r.end || r.end>map.newCount)atomicAdd(count+2,1);
    else if(r.change==mesh3d::LeafChange::Refined)atomicAdd(count,1);
    else if(r.change==mesh3d::LeafChange::Coarsened)atomicAdd(count+1,1);
}

struct Metrics {
    double velocity=0.,dp=0.,pressure=0.,slope=0.,shear=0.,flux=0.,volume=0.,momentum=0.,energy=0.,tangent=0.;
    void error(double& peak,Dual x,double expected=0.,double dx=0.) {
        require(std::isfinite(x.v+x.d),"nonfinite plate state");
        peak=std::max(peak,std::abs(x.v-expected));
        tangent=std::max(tangent,std::abs(x.d-dx));
    }
};

template<class T>
void inspect(TranslatingPlate<T>& flow,Flight<T> data,Loads<T>& loads,Metrics& e) {
    auto v=flow.view();
    auto& m=v.space.domain;
    auto mesh=m.mesh;
    flow.pressure(data,loads);
    gpu::DeviceArray<Field<T>> fields(m.count);
    reconstruct(v.space,v.relative,fields.data());
    gpu::DeviceArray<Vec<T>> diff(mesh.count);
    errors<<<blocks(mesh.count),threads>>>(v,fields.data(),data,flow.time(),diff.data());
    for(auto u:diff.download())for(int j=0;j<3;j++)e.error(e.velocity,u[j]);
    auto cells=copy(mesh.cells,mesh.count);
    auto faces=copy(mesh.faces,mesh.faceCount);
    auto wall=copy(loads.faces(),mesh.faceCount);
    auto exchanges=copy(flow.exchanges(),mesh.faceCount);
    double drop=0.,change=0.,aperture=0.,dAperture=0.,total=0.,derivative=0.;
    double scale=Dual(data.scale).d;
    int chord=(data.axis+1)%3;
    for(auto& c:cells) {
        total+=Dual(c.volume).v;
        derivative+=Dual(c.volume).d;
    }
    e.error(e.volume,{total,derivative},1.);
    auto hat=[](double x) {
        double a=std::abs(x-.5);
        return a<.125?1.-32.*a*a:2.*(1.-4.*a)*(1.-4.*a);
    };
    for(int i=0;i<mesh.faceCount;i++) {
        auto& f=faces[i];
        if(f.boundary==Boundary::Lower || f.boundary==Boundary::Upper) {
            int sign=f.boundary==Boundary::Lower?1:-1;
            double x=Dual(f.centre[chord]).v;
            double base=head*(.25-std::abs(x-.5)),lo=x,hi=x;
            for(int k=0;k<f.polygon.count;k++) {
                double a=Dual(f.polygon.point[k][chord]).v;
                lo=std::min(lo,a);hi=std::max(hi,a);
            }
            double expected=-nu*along*(hat(lo)+4.*hat(x)+hat(hi))/6.;
            e.error(e.pressure,wall[i].pressure,sign*base,scale*sign*base);
            e.error(e.slope,wall[i].normalDerivative,2.*sign*base,2.*scale*sign*base);
            e.error(e.shear,wall[i].shear.x);
            e.error(e.shear,wall[i].shear.y,expected,scale*expected);
            Dual pressure=wall[i].pressure,area=f.area;
            drop+=sign*pressure.v*area.v;
            change+=sign*(pressure.d*area.v+pressure.v*area.d);
        } else if(f.left>=0 && f.right>=0) {
            int l=cells[f.left].layer,r=cells[f.right].layer;
            if(std::min(l,r)==2 && std::max(l,r)==3) {
                aperture+=(l<r?1.:-1.)*Dual(exchanges[i].mass).v;
                dAperture+=(l<r?1.:-1.)*Dual(exchanges[i].mass).d;
            }
        }
    }
    e.error(e.dp,{drop,change},.125*head,.125*scale*head);
    e.error(e.flux,{aperture,dAperture},drive/96.);
}

template<class T>
void run(int axis,bool adaptive,int steps,int interval) {
    using Clock=std::chrono::steady_clock;
    Flight<T> data{.3421,steps*dt,axis};
    if constexpr(std::is_same_v<T,Dual>) {
        data.amplitude.d=.023;
        data.scale.d=-.31;
    }
    int x=(axis+1)%3,y=(axis+2)%3;
    mesh::Geometry wall;
    for(int i=0;i<4;i++) {
        Point q{};
        q[x]=i==0 || i==3?.25:.75;q[y]=initial;q[axis]=i>=2?1.:0.;
        wall.positions.push_back({q.x,q.y,q.z});
    }
    wall.triangles={{0,2,1},{0,3,2}};
    using namespace octree;
    MotionGrid3D config{};
    config.domain={{0,0,0},{1,1,1}};
    config.root={mesh::rootSpacing(1.,axis==0?2:8),mesh::rootSpacing(1.,axis==1?2:8),
                 mesh::rootSpacing(1.,axis==2?2:8)};
    config.level=2;
    // The two periodic end planes are the true endpoints of the
    // input triangles. Chord and excursion remain strictly interior.
    Point lo{},hi{1.,1.,1.};
    lo[x]=.25;hi[x]=.75;lo[y]=.32;hi[y]=.67;
    config.envelope={{lo.x,lo.y,lo.z},{hi.x,hi.y,hi.z}};
    config.periodic=PeriodicAxes((1u<<axis)|(1u<<y));
    config.classifyZones=false;config.trackLeafMap=true;
    IbmMotion3D motion(config,wall,adaptive);
    gpu::DeviceArray<mesh::Vec3d> points(4);
    mesh3d::FacePatches3D patches;
    gpu::DeviceArray<T> cuts;
    cuts.upload({-2.,initial-.097,initial-.042,initial,initial+.042,initial+.097,3.});
    Vec<T> normal{},tangent{};
    normal[y]=1.;tangent[x]=1.;
    PlateLayers<T> rest{{normal,cuts.data(),6},{3,tangent,.25,.75}};
    TranslatingPlate<T> flow(rest,{nu,0.},true,false,.2);
    Loads<T> loads;
    Metrics e;
    double gridMs=0.,transferMs=0.,stepsMs=0.;
    int updates=0;
    gpu::DeviceArray<int> changed(3);
    changed.fillBytes(0);
    unsigned previous=0;
    auto rebuild=[&](int i) {
        auto begin=Clock::now();
        if(i)flow.captureTree();
        vertices<<<1,32>>>(data,flow.time(),points.data());
        VertexFrame3D frame{{points.data(),4},{},VertexMemory::Device};
        auto t=motion.updateVertices({&frame,1});
        auto map=motion.leafMap();
        require(map.oldCount==previous && (!i || map.newCount==t.count),"stale ArborMesh map");
        if(i)changes<<<blocks(previous),threads>>>(map,changed.data());
        previous=t.count;
        auto table=patches.build(t);
        gpu::check(cudaDeviceSynchronize(),"refresh dynamic plate mesh");
        auto split=Clock::now();
        if(i) {
            flow.rezone(t,table,data);
            auto r=copy(flow.report(),1).front();
            for(int j=0;j<3;j++)e.error(e.momentum,r.remainingGap[j]);
            Dual a=r.finalEnergy,b=r.mappedEnergy;
            e.error(e.energy,{a.v/b.v,(a.d-a.v/b.v*b.d)/b.v},1.);
            updates++;
        } else flow.initialize(t,table,data);
        gpu::check(cudaDeviceSynchronize(),"new moving plate state");
        gridMs+=std::chrono::duration<double,std::milli>(split-begin).count();
        transferMs+=std::chrono::duration<double,std::milli>(Clock::now()-split).count();
    };
    rebuild(0);
    auto initialState=flow.view().relative;
    auto bad=data;bad.amplitude=1.;
    bool rejected=false;
    try {flow.step(bad,.5*bad.period);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected && flow.time()==0. && flow.view().relative==initialState,"seam collision accepted");
    inspect(flow,data,loads,e);
    for(int i=1;i<=steps;i++) {
        auto start=Clock::now();
        flow.step(data,dt);
        gpu::check(cudaDeviceSynchronize(),"periodic plate step");
        stepsMs+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if(interval && i%interval==0) {
            inspect(flow,data,loads,e);
            rebuild(i);
            inspect(flow,data,loads,e);
        }
    }
    if(!interval || steps%interval)inspect(flow,data,loads,e);
    auto count=changed.download();
    require(!count[2] && bool(count[0])==(adaptive && updates) && bool(count[1])==(adaptive && updates),
            "missing or unexpected octree transition");
    std::cout<<"axis="<<axis<<" adaptive="<<adaptive<<" steps="<<steps<<" updates="<<updates
             <<" split="<<count[0]<<" merged_from="<<count[1]<<" leaves="<<previous
             <<" u="<<e.velocity<<" p="<<e.pressure
             <<" dpdn="<<e.slope<<" drop="<<e.dp<<" tau="<<e.shear<<" flow="<<e.flux
             <<" volume="<<e.volume<<" gap="<<e.momentum<<" energy="<<e.energy<<" tangent="<<e.tangent
             <<" grid_ms="<<gridMs/(updates+1)<<" regrid_ms="<<transferMs/(updates+1)
             <<" step_ms="<<stepsMs/steps<<'\n';
    require(e.velocity<1.e-9 && e.pressure<1.e-8 && e.slope<1.e-7 && e.dp<1.e-8 &&
            e.shear<1.e-10 && e.flux<1.e-10 && e.volume<1.e-10 && e.momentum<1.e-10 &&
            e.energy<1.e-10 && e.tangent<1.e-7,"moving finite plate");
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(10);
    run<double>(2,true,8,2);
    run<double>(0,false,8,4);
    run<Dual>(1,true,8,2);
    if(argc>1)for(int interval:{0,16,8,4})run<double>(2,true,64,interval);
}
