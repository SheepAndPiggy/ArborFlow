#include "ring_fixture.cuh"
#include <RootSpacing.hpp>
#include <OctreeNeighbors.cuh>
#include "three/sharp/translation.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <type_traits>
#include <string_view>

using namespace sharp_test;
using arborflow::Dual;
namespace {
constexpr double inner=.1327,outer=.2963,nu=.001;
constexpr double width=outer*outer-inner*inner;
constexpr double amplitude=.05*4./(width*width);

template<class T> struct Motion {
    Rings<T> reference;
    Vec<T> speed,acceleration;
    bool profile;
    __device__ Translation<T> pose(double t) const {
        return {speed*t+acceleration*(.5*t*t),speed+acceleration*t,acceleration};
    }
    __device__ T radius2(Vec<T> x) const {
        auto p=x-reference.centre;
        p[reference.axis]=0.;
        return dot(p,p);
    }
    __device__ Vec<T> velocity(Vec<T> x,double t) const {
        auto u=pose(t).velocity;
        if(profile) {
            T s=radius2(x);
            u[reference.axis]=u[reference.axis]+amplitude*(s-inner*inner)*(outer*outer-s);
        }
        return u;
    }
    __device__ Vec<T> rate(Vec<T>,double) const {return acceleration;}
    __device__ Vec<T> force(Vec<T> x,double) const {
        Vec<T> f{};
        if(profile)f[reference.axis]=-4.*nu*amplitude*(inner*inner+outer*outer-4.*radius2(x));
        return f;
    }
};

template<class T>
__global__ void errors(MovingView<T> v,const Field<T>* field,const FaceLoad<T>* load,
                       Motion<T> data,double t,Vec<T>* velocity,Vec<T>* stress) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto& s=v.space;
    auto& m=s.domain.mesh;
    if(i<m.count) {
        int c=s.domain.group[i];
        auto& a=s.mass[c];
        auto x=m.cells[i].centre;
        auto u=evaluate(field[c],a.chart.local(x),a.chart.grad,a.cubic).u;
        velocity[i]=v.velocity(u)-data.velocity(v.position(x)-v.current->position,t);
    }
    if(i>=m.faceCount)return;
    auto& f=m.faces[i];
    bool low=f.boundary==Boundary::Lower;
    if(!low && f.boundary!=Boundary::Upper){stress[i]={};return;}
    auto x=v.position(f.centre)-v.current->position-data.reference.centre;
    auto n=f.normal*(low?-1.:1.);
    T p=-dot(data.acceleration,x);
    T slope=-dot(data.acceleration,n);
    T shear=data.profile?2.*nu*amplitude*width*(low?inner:outer):0.;
    auto& point=load[i];
    stress[i]={point.pressure-p,point.normalDerivative-slope,point.shear[m.axis]-shear};
}

constexpr int stations=720;
// Follow the same physical material stations across chart and leaf
// changes. Only the ownership query is displaced towards the fluid.
template<class T>
__global__ void traces(const __grid_constant__ MovingView<T> v,const __grid_constant__ Coupling<T> op,
                       const T* pressure,const T* gauge,const Field<T>* field,Motion<T> data,Vec<T>* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=2*stations)return;
    auto& r=v.region.rings;
    int d=r.axis;
    bool low=i<stations;
    double theta=(i%stations+.371)*2.*pi/stations;
    Vec<T> e{};
    e[r.u()]=cos(theta);e[r.v()]=sin(theta);
    double radius=low?inner:outer;
    auto x=r.centreAtCut()+e*radius;
    x[d]=.317+v.origin->position[d];
    x[d]=x[d]-floor(value(x[d]));
    auto n=e*(low?-1.:1.);
    auto q=value(x-n*1.e-13);
    auto tree=v.region.tree;
    auto leaf=octree::locateLeaf(tree,{q.x,q.y,q.z});
    out[i]={NAN,NAN,NAN};
    if(leaf>=tree.count)return;
    auto& m=v.space.domain;
    int cell=low?m.mesh.leafStart[leaf]:m.mesh.leafStart[leaf+1]-1;
    if(cell<m.mesh.leafStart[leaf] || cell>=m.mesh.leafStart[leaf+1] ||
       m.mesh.cells[cell].layer!=(low?0:r.layers-1))return;
    int c=m.group[cell];
    auto& a=v.space.mass[c];
    auto z=a.chart.local(x),centre=a.chart.local(m.groups[c].centre);
    auto b=pressure+c*np;
    auto extra=curvature(op,c,pressure);
    T p=pressureValue(b,z,extra,centre)+*gauge;
    auto grad=pressureGradient(b,z,a.chart.grad,extra,centre);
    auto velocity=evaluate(field[c],z,a.chart.grad,a.cubic);
    T shear=-nu*(velocity.grad.col[r.u()][d]*n[r.u()]+velocity.grad.col[r.v()][d]*n[r.v()]);
    T exact=data.profile?2.*nu*amplitude*width*radius:0.;
    out[i]={p+radius*dot(e,data.acceleration),dot(grad+data.acceleration,n),shear-exact};
}

struct WallError {
    double p=0.,slope=0.,shear=0.,shearL2=0.,jumpP=0.,jumpShear=0.;
};

struct Metrics {
    WallError wall[2];
    Point before[2*stations]{};
    double u=0.,du=0.,p=0.,dp=0.,slope=0.,shear=0.,dshear=0.,force=0.,dforce=0.;
    double momentum=0.,jump=0.;
    int minCount=INT_MAX,maxCount=0;
};
template<class T>
double inspect(TranslatingRings<T>& flow,const Motion<T>& data,Metrics& m,Loads<T>& loads,bool after=false) {
    auto view=flow.view();
    auto& mesh=view.space.domain.mesh;
    int n=view.space.domain.count,axis=mesh.axis;
    m.minCount=std::min(m.minCount,n);m.maxCount=std::max(m.maxCount,n);
    auto pressure=flow.pressure(data,loads);
    gpu::DeviceArray<Field<T>> field(n);
    gpu::DeviceArray<Vec<T>> velocity(mesh.count),stress(mesh.faceCount);
    reconstruct(view.space,view.relative,field.data());
    errors<<<blocks(std::max(mesh.count,mesh.faceCount)),threads>>>(
        view,field.data(),loads.faces(),data,flow.time(),velocity.data(),stress.data());
    gpu::check(cudaGetLastError(),"moving cylinder samples");
    auto update=[](double& v,double x) {
        require(std::isfinite(x),"nonfinite moving annulus field");
        v=std::max(v,std::abs(x));
    };
    for(auto v:velocity.download())for(int d=0;d<3;d++) {
        Dual w=v[d];
        update(m.u,w.v);update(m.du,w.d);
    }
    for(auto v:stress.download()) {
        update(m.p,Dual(v.x).v);update(m.dp,Dual(v.x).d);
        update(m.slope,Dual(v.y).v);
        update(m.shear,Dual(v.z).v);update(m.dshear,Dual(v.z).d);
    }
    gpu::DeviceArray<Vec<T>> samples(2*stations);
    traces<<<blocks(2*stations),threads>>>(view,flow.coupling(),pressure,loads.pressureShift(),
                                         field.data(),data,samples.data());
    auto valuesAtPoints=samples.download();
    for(int side:{0,1}) {
        auto& w=m.wall[side];
        double ss=0.;
        for(int k=side*stations;k<(side+1)*stations;k++) {
            auto q=valuesAtPoints[k];
            Point point{Dual(q.x).v,Dual(q.y).v,Dual(q.z).v};
            update(w.p,point.x);update(w.slope,point.y);update(w.shear,point.z);
            ss+=point.z*point.z;
            if(after) {
                update(w.jumpP,point.x-m.before[k].x);
                update(w.jumpShear,point.z-m.before[k].z);
            } else m.before[k]=point;
        }
        update(w.shearL2,std::sqrt(ss/stations));
    }
    auto faces=copy(mesh.faces,mesh.faceCount);
    auto values=copy(loads.faces(),mesh.faceCount);
    double force[2][3]{},tangent[2][3]{};
    for(int i=0;i<mesh.faceCount;i++) {
        bool lo=faces[i].boundary==Boundary::Lower;
        if(!lo && faces[i].boundary!=Boundary::Upper)continue;
        for(int d=0;d<3;d++) {
            Dual v=values[i].flux[d];
            force[!lo][d]+=v.v;
            tangent[!lo][d]+=v.d;
        }
    }
    for(int j:{0,1})for(int d=0;d<3;d++) {
        double r=j?outer:inner;
        double area=(j?-1.:1.)*pi*r*r;
        Dual a=data.acceleration[d];
        double exact=d==axis && data.profile?4.*pi*r*r*nu*amplitude*width:area*a.v;
        update(m.force,force[j][d]-exact);
        update(m.dforce,tangent[j][d]-area*a.d);
    }
    return force[0][(axis+1)%3];
}
template<class T>
void run(int roots,int axis,bool frame,bool profile,int steps,int interval,double depth=1.,bool fixed=false,
         TransferFit fit=TransferFit::Mass) {
    auto make=[](double v,double d)->T {
        if constexpr(std::is_same_v<T,Dual>)return {v,d};
        else return v;
    };
    int x=(axis+1)%3,y=(axis+2)%3;
    Vec<T> centre{},speed{},g{};
    centre[x]=.3531;centre[y]=.4793;
    speed[x]=make(72.,.73);speed[y]=make(19.,-.27);speed[axis]=14.;
    g[x]=make(.61,.11);g[y]=make(-.33,-.07);
    gpu::DeviceArray<T> radius;
    radius.upload({inner,inner+.0263*depth,inner+.0613*depth,
                   outer-.0473*depth,outer-.0233*depth,outer});
    Rings<T> rest{centre,axis,radius.data(),5};
    Motion<T> data{rest,speed,g,profile};
    TranslatingRings<T> flow(rest,2,{nu,0.,Diffusion::Laplace,Penalty::Trace},frame,true,.35);
    flow.setTransferFit(fit);
    octree::OcTreeData tree({{0,0,0},{1,1,1}},
        {mesh::rootSpacing(1.,axis==0?2:roots),mesh::rootSpacing(1.,axis==1?2:roots),
         mesh::rootSpacing(1.,axis==2?2:roots)},octree::PeriodicAxes(1u<<axis));
    mesh3d::FacePatches3D patches;
    gpu::DeviceArray<std::uint8_t> mask;
    int split=0,changes=0,contact=0;
    auto cut=[&](int step) {
        if(step)flow.captureTree();
        if(fixed?!step:step && !changes) {
            auto t=tree.deviceView();
            mask.resizeDiscard(t.count);
            markRing<<<blocks(t.count),threads>>>(t,axis,mask.data());
            tree.splitLeaves(mask.data());tree.balance();
        }
        for(int pass=0;pass<8;pass++) {
            auto t=tree.deviceView();
            auto count=tree.splitLeaves(flow.markDisconnected(t,data,flow.time()));
            if(!count)break;
            split+=count;
            tree.balance();
        }
        auto t=tree.deviceView();
        auto table=patches.build(t);
        if(!step)flow.initialize(t,table,data);
        else {
            auto overlay=flow.rezone(t,table,data);
            ++changes;contact+=overlay.contact;
        }
    };
    cut(0);
    Metrics m;
    Loads<T> loads;
    double before=inspect(flow,data,m,loads),stageMs=0.,rezoneMs=0.;
    using Clock=std::chrono::steady_clock;
    constexpr double dt=.0001;
    for(int i=1;i<=steps;i++) {
        auto start=Clock::now();
        flow.step(data,dt);
        gpu::check(cudaDeviceSynchronize(),"annular step");
        stageMs+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if(i%(interval?interval:6) && i!=steps)continue;
        before=inspect(flow,data,m,loads);
        if(!interval)continue;
        auto cutTime=Clock::now();
        cut(i);
        gpu::check(cudaDeviceSynchronize(),"rezone annulus");
        rezoneMs+=std::chrono::duration<double,std::milli>(Clock::now()-cutTime).count();
        auto r=copy(flow.report(),1).front();
        for(int d=0;d<3;d++)m.momentum=std::max(m.momentum,std::abs(Dual(r.remainingGap[d]).v));
        auto after=inspect(flow,data,m,loads,true);
        m.jump=std::max(m.jump,std::abs(after-before));
    }
    std::cout<<"roots="<<roots<<" axis="<<axis<<" frame="<<frame<<" profile="<<profile
             <<" dual="<<std::is_same_v<T,Dual><<" groups="<<m.minCount<<".."<<m.maxCount
             <<" depth="<<depth<<" initial_refinement="<<fixed<<" gradient_fit="<<(fit==TransferFit::WallGradient)
             <<" steps="<<steps<<" changes="<<changes<<" splits="<<split<<" events="<<contact
             <<" u="<<m.u<<" p="<<m.p<<" dpdn="<<m.slope<<" shear="<<m.shear
             <<" force="<<m.force<<" force_jump="<<m.jump<<" momentum="<<m.momentum
             <<" du="<<m.du<<" dp="<<m.dp<<" dshear="<<m.dshear<<" dforce="<<m.dforce
             <<" ms_step="<<stageMs/steps<<" ms_rezone="<<(changes?rezoneMs/changes:0.)<<'\n';
    for(int side:{0,1}) {
        auto& w=m.wall[side];
        double ref=profile?2.*nu*amplitude*width*(side?outer:inner):1.;
        std::cout<<"side="<<side<<" stations="<<stations<<" p_max="<<w.p<<" dpdn_max="<<w.slope
                 <<" shear_max="<<w.shear/ref<<" shear_L2="<<w.shearL2/ref
                 <<" p_jump="<<w.jumpP<<" shear_jump="<<w.jumpShear/ref<<'\n';
        require(w.p<1.e-7 && w.slope<1.e-5 && w.jumpP<1.e-7,"moving wall pressure");
        if(!profile)require(w.shear<1.e-8,"spurious wall shear");
        else require(w.shear<.025*ref && w.shearL2<.012*ref && w.jumpShear<.025*ref,
                     "moving wall shear");
    }
    require((fixed || m.maxCount>m.minCount) && m.momentum<1.e-9,"annulus transfer missing or nonconservative");
    if(!profile) {
        require(m.u<1.e-8 && m.p<1.e-7 && m.slope<1.e-5 && m.shear<1.e-8 &&
                m.force<1.e-7 && m.jump<1.e-7,"accelerating annulus pressure or shear");
        require(m.du<1.e-7 && m.dp<1.e-6 && m.dshear<1.e-7 && m.dforce<1.e-6,
                "accelerating annulus tangent");
    }
    // A discontinuous velocity must not destroy the current state.
    auto original=flow.view();
    double t=flow.time();
    data.speed[x]=0.;
    bool rejected=false;
    try {flow.step(data,dt);} catch(const std::invalid_argument&){rejected=true;}
    require(rejected && flow.view().relative==original.relative && flow.time()==t,
            "invalid motion changed the accepted state");
}
}
int main(int argc,char** argv) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    run<double>(8,2,true,false,12,4);
    run<double>(8,0,false,false,12,4);
    run<Dual>(8,1,true,false,12,4);
    run<Dual>(8,1,true,false,12,4,1.,false,TransferFit::WallGradient);
    if(argc==1)run<double>(12,2,true,true,24,6,.5,true);
    if(argc>1 && std::string_view(argv[1])=="fit") {
        for(double depth:{1.,.5})for(int interval:{0,24,6,3})
            run<double>(12,2,true,true,24,interval,depth,true,TransferFit::WallGradient);
    } else if(argc>1 && std::string_view(argv[1])=="control") {
        for(double depth:{1.,.5})for(int interval:{0,24,6,3})
            run<double>(12,2,true,true,24,interval,depth,true);
    } else if(argc>1) {
        for(int n:{8,12,16})for(bool frame:{false,true})run<double>(n,2,frame,true,24,6);
    }
}
