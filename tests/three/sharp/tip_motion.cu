#include "slit.cuh"
#include "tip_check.cuh"
#include "three/sharp/translation.cuh"
#include "check.hpp"
#include <FixedMotion3D.hpp>
#include <RootSpacing.hpp>
#include <Refinement3D.hpp>
#include <chrono>
#include <iomanip>
#include <string_view>
#include <type_traits>

using namespace sharp_test;
using namespace sharp_test::slit;
using arborflow::Dual;
namespace {

template<class T> struct Path {
    T excursion;
    double duration;
    bool oscillate=false;
    __device__ Translation<T> pose(double t) const {
        Translation<T> p{};
        if(oscillate) {
            double w=2.*pi/duration;
            p.position.y=excursion*(.5-.5*cos(w*t));
            p.velocity.y=excursion*(.5*w*sin(w*t));
            p.acceleration.y=excursion*(.5*w*w*cos(w*t));
        } else {
            p.position.y=excursion*(t/duration);
            p.velocity.y=excursion/duration;
        }
        return p;
    }
    __device__ Vec<T> rate(Vec<T>,double t) const {return pose(t).acceleration;}
};

// World axes (chord, normal, -span). The compact slit solution has
// a changing amplitude and no disturbance on the outer box boundary.
struct Profile : Path<double> {
    bool alternate;
    __host__ __device__ static double size(double t) {return strength*(1.+.15*sin(20.*t));}
    __device__ Point velocity(Point p,double t) const {
        auto u=Slit{alternate}.sample({p.x,-p.z,p.y},size(t)).u;
        return pose(t).velocity+Point{u.x,u.z,-u.y};
    }
    __device__ Point force(Point p,double t) const {
        auto m=Slit{alternate}.sample({p.x,-p.z,p.y},size(t));
        auto f=m.f+m.u*(strength*3.*cos(20.*t)/size(t));
        return pose(t).acceleration+Point{f.x,f.z,-f.y};
    }
};

// Independent smooth 3D forcing, no imposed singular velocities.
template<class T> struct Pulse : Path<T> {
    __device__ Vec<T> velocity(Vec<T>,double t) const {return this->pose(t).velocity;}
    __device__ Vec<T> force(Vec<T> p,double t) const {
        T x=p.x-tip,s=radial::sine(2.*pi*p.z),y=radial::sine(2.*pi*p.y);
        return {(.7+.31*t)*y+.13*s,.83*x*(1.+.14*s),.15*x*y};
    }
};

template<class T>
__global__ void vertices(Path<T> motion,double time,mesh::Vec3d* points) {
    int i=threadIdx.x;
    if(i<4)points[i]={i==0 || i==3?.25:.75,.5+value(motion.pose(time).position.y),i>=2?1.:0.};
}

octree::MotionGrid3D domain(int n) {
    using namespace octree;
    MotionGrid3D g{};
    g.domain={{0.,0.,0.},{1.,1.,1.}};
    g.root={mesh::rootSpacing(1.,n),mesh::rootSpacing(1.,n),.5};
    g.periodic=PeriodicAxes::Y|PeriodicAxes::Z;
    g.level=kBaseLevel+1;
    g.envelope={{.25,.48,0.},{.75,.71,1.}};
    g.classifyZones=false;
    return g;
}

template<class T> struct Grid {
    octree::IbmMotion3D tree;
    mesh3d::FacePatches3D patches;
    gpu::DeviceArray<mesh::Vec3d> point{4};
    gpu::DeviceArray<T> h;
    octree::Refinement3D targets;
    explicit Grid(int n,bool band,double width=.042) : tree(domain(n),
        mesh::Geometry{{{.25,.5,0.},{.75,.5,0.},{.75,.5,1.},{.25,.5,1.}},{{0,2,1},{0,3,2}}},true) {
        h.upload({-2.,.39,.5-width,.5,.5+width,.61,3.});
        if(band) {
            octree::DistanceBand3D request{.24,.24,2};
            targets.setBands({&request,1});
        }
    }
    TipLayers<T> layers(T radius) {
        return {{{{0.,1.,0.},h.data(),6},{3,{1.,0.,0.},.25,.75}},1,radius};
    }
    template<class Solver,class Data>
    void build(Solver& flow,Data data,bool initial) {
        using namespace octree;
        if(!initial)flow.captureTree();
        vertices<T><<<1,32>>>(data,flow.time(),point.data());
        VertexFrame3D frame{{point.data(),4},{},VertexMemory::Device};
        auto t=tree.updateVertices({&frame,1},targets);
        auto faces=patches.build(t);
        if(initial)flow.initialize(t,faces,data);
        else flow.rezone(t,faces,data);
    }
};

// Apply the actual linear viscous operator. Subtracting two residuals
// at identical velocity cancels advection, including its surface flux.
struct Quiet {
    __device__ Point velocity(Point,double) const {return {};}
    __device__ Point force(Point,double) const {return {};}
};

__global__ void randomField(Space<double> s,Point* v) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<s.domain.count*nodes)
        v[i]=i%nodes<s.mass[i/nodes].first()?Point{}:Point{sin(.31*i),sin(.83*i),cos(.62*i)};
}

using Modes=TipVector<double>;
__global__ void difference(int n,int faces,Point* viscous,const Point* free,
                           Modes* lift,const Modes* other) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)viscous[i]=free[i]-viscous[i];
    if(i<faces)for(int j=0;j<tipCount;j++)lift[i][j]=other[i][j]-lift[i][j];
}

__global__ void normalize(int n,Point* u,Modes* alpha,const double* E) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    double rate=sqrt(.5 / *E);
    if(i<n)u[i]=u[i]*rate;
    if(i<tipCount)(*alpha)[i]*=rate;
}

// A diagnostic lower estimate, not an unconditional stability bound.
// Include the velocity lift and its cross mass in every norm.
void spectrum(int n,double phase,double support,double width,double R) {
    Grid<double> mesh(n,true,width);
    Profile data{{.17231,1.},false};
    auto layers=mesh.layers(R);
    TranslatingTip<double> flow(layers,{visc,0.},true,true,support);
    vertices<double><<<1,32>>>(data,phase,mesh.point.data());
    octree::VertexFrame3D frame{{mesh.point.data(),4},{},octree::VertexMemory::Device};
    auto tree=mesh.tree.updateVertices({&frame,1},mesh.targets);
    flow.initialize(tree,mesh.patches.build(tree),data,phase);
    auto op=flow.coupling();
    auto s=op.space;
    flow.wall(data);
    auto end=flow.view().relative.tip;
    Projection<double> solver(op,true);
    Momentum<double> momentum(op);
    edge::Correction<double> lift(op,end,momentum,solver);
    int size=s.domain.count*nodes,faces=3*s.domain.mesh.faceCount;
    gpu::DeviceArray<Point> u(size),free(size),diff(size);
    gpu::DeviceArray<Modes> alpha(1),other(faces);
    gpu::DeviceArray<double> energy(1);
    randomField<<<blocks(size),threads>>>(s,u.data());
    alpha.fillBytes(0);
    lift.projectRegular(solver,u.data(),nullptr);
    lift.energy(u.data(),alpha.data(),energy.data());
    for(int i=1;i<=32;i++) {
        normalize<<<blocks(size),threads>>>(size,u.data(),alpha.data(),energy.data());
        edge::Lift<double,Quiet> input{{},end,0.,alpha.data(),other.data()};
        momentum.residual(u.data(),free.data(),input,0.,0.,{0.,0.});
        input.nu=visc;
        input.edgeTests=lift.integrals();
        momentum.residual(u.data(),diff.data(),input,0.,0.,{visc,0.});
        difference<<<blocks(std::max(size,faces)),threads>>>(size,faces,diff.data(),free.data(),
                                                            input.edgeTests,other.data());
        lift.apply(solver,diff.data(),nullptr);
        edge::update<double><<<1,1>>>(lift.coefficients(),alpha.data());
        u.swap(diff);
        lift.energy(u.data(),alpha.data(),energy.data());
        if(i==16 || i==32) {
            double norm=std::sqrt(2.*energy.download()[0]);
            require(std::isfinite(norm) && norm>0.,"invalid tip diffusion norm");
            std::cout<<"n="<<n<<" phase="<<phase<<" support="<<support<<" width="<<width
                     <<" R="<<R<<" groups="<<s.domain.count
                     <<" iteration="<<i<<" norm="<<norm<<" dt_visc="<<2.5127453266/norm<<'\n';
        }
    }
}

// All coordinate-time perturbations are taken at the same material
// phase. The derivatives of the discrete refinement decisions are not
// presumed to exist. Compare connectivity before comparing coefficients.
struct Response {
    std::vector<int> groups,wall;
    std::vector<Dual> field,amplitude,pressure,shear,energy;
};

template<class T>
Response pulse(double h) {
    auto seed=[h](double x,double dx) {
        if constexpr(std::is_same_v<T,Dual>)return Dual{x+dx*h,dx};
        else return x+h*dx;
    };
    constexpr double dt=4.e-5;
    Pulse<T> data{{seed(.17231,.017),8.*dt}};
    Grid<T> mesh(8,false);
    TranslatingTip<T> flow(mesh.layers(seed(.19,-.011)),{seed(visc,.0003),0.},true,true);
    mesh.build(flow,data,true);
    bool refused=false;
    try {flow.step(data,2.*data.duration);}catch(const std::invalid_argument&){refused=true;}
    require(refused && flow.time()==0.,"support crossed the periodic seam");

    Response out;
    double div=0.,linear=0.,work=0.,gap=0.;
    auto observe=[&]() {
        auto part=flow.coupling().space.domain;
        auto w=copy(flow.wall(data),part.mesh.faceCount);
        auto state=flow.view().relative;
        auto regular=copy(state.regular,part.count*nodes);
        auto error=constraints(state,regular);
        require(std::isfinite(error.div+error.linear+error.work),"invalid moving divergence");
        div=std::max(div,error.div);
        linear=std::max(linear,error.linear);
        work=std::max(work,error.work);
        auto ids=copy(part.group,part.mesh.count);
        out.groups.push_back(part.mesh.count);
        out.groups.insert(out.groups.end(),ids.begin(),ids.end());
        for(auto v:regular)for(int j=0;j<3;j++)out.field.push_back(v[j]);
        auto faces=copy(part.mesh.faces,part.mesh.faceCount);
        out.wall.push_back(part.mesh.faceCount);
        for(int i=0;i<part.mesh.faceCount;i++) {
            if(faces[i].boundary!=Boundary::Lower && faces[i].boundary!=Boundary::Upper)continue;
            out.wall.push_back(faces[i].boundary==Boundary::Lower?i+1:-i-1);
            out.pressure.push_back(w[i].x);
            out.shear.push_back(w[i].y);out.shear.push_back(w[i].z);
        }
        auto a=copy(state.alpha,1)[0];
        for(int i=0;i<tipCount;i++)out.amplitude.push_back(a[i]);
        out.energy.push_back(copy(flow.energy(),1)[0]);
        return a;
    };
    for(int i=1;i<=8;i++) {
        flow.step(data,dt);
        if(i!=3 && i!=6)continue;
        auto a=observe();
        mesh.build(flow,data,false);
        auto b=observe();
        for(int j=0;j<tipCount;j++)
            require(Dual(a[j]).v==Dual(b[j]).v && Dual(a[j]).d==Dual(b[j]).d,"lift changed across cut");
        auto report=copy(flow.report(),1)[0];
        for(int j=0;j<3;j++) {
            Dual g=report.remainingGap[j];
            require(std::isfinite(g.v+g.d),"nonfinite remap");
            gap=std::max(gap,std::abs(g.v)+std::abs(g.d));
        }
    }
    observe();
    std::cout<<"h="<<h<<" div="<<div<<" tangent="<<linear<<" work="<<work<<" gap="<<gap<<'\n';
    require(gap<1.e-10 && div<1.e-9 && linear<1.e-8 && work<1.e-10,"moving slit constraints");
    return out;
}

void derivatives() {
    auto tangent=pulse<Dual>(0.);
    for(double h:{1.e-4,2.e-5}) {
        auto minus=pulse<double>(-h),plus=pulse<double>(h);
        for(auto a:{&minus,&plus})require(tangent.groups==a->groups && tangent.wall==a->wall,
                                         "topology changed during derivative check");
        std::cout<<"h="<<h<<" fd(regular,alpha,p,tau,energy)=";
        double peak=0.;
        for(auto member:{&Response::field,&Response::amplitude,&Response::pressure,&Response::shear,
                         &Response::energy}) {
            auto& v=tangent.*member;
            auto& left=minus.*member;
            auto& right=plus.*member;
            require(left.size()==v.size() && right.size()==v.size(),"incompatible field layout");
            double err=0.,norm=0.;
            for(std::size_t j=0;j<v.size();j++) {
                double fd=(right[j].v-left[j].v)/(2.*h);
                err+=std::pow(fd-v[j].d,2);norm+=fd*fd;
            }
            require(norm>0. && std::isfinite(norm+err),"invalid slit response");
            double relative=std::sqrt(err/norm);
            std::cout<<" "<<relative;
            peak=std::max(peak,relative);
        }
        std::cout<<'\n';
        require(peak<1.e-4,"moving slit derivative");
    }
}

struct Observation {
    double p,tau,energy;
    TipVector<double> alpha;
};

Observation measure(TranslatingTip<double>& flow,Profile data) {
    auto m=flow.coupling().space.domain.mesh;
    auto w=copy(flow.wall(data),m.faceCount);
    auto v=flow.view().relative;
    auto faces=copy(m.faces,m.faceCount);
    double p=0.,shear=0.,area=0.;
    double strength=Profile::size(flow.time()),odd=data.alternate?-.7:1.;
    for(int i=0;i<m.faceCount;i++) {
        auto& f=faces[i];
        if(f.left<0 || (f.boundary!=Boundary::Lower && f.boundary!=Boundary::Upper))continue;
        int hi=f.boundary==Boundary::Lower?i:i+1,lo=2*i+1-hi;
        double a=1.,b=0.;
        for(int k=0;k<f.polygon.count;k++) {
            double x=tip-f.polygon.point[k].x;
            a=std::min(a,x);b=std::max(b,x);
        }
        double integral=tractionIntegral(b,data.alternate)-tractionIntegral(a,data.alternate);
        double c=strength*visc*integral/(b-a);
        p+=std::abs(w[hi].x-w[lo].x-12.*c)*f.area;
        shear+=std::abs(.5*(w[hi].y+w[lo].y)-2.*odd*c)*f.area;
        area+=f.area;
    }
    closeTo(area,.5,1.e-12,"moving slit area");
    double scale=strength*visc*tractionIntegral(radius,data.alternate);
    double energy=copy(flow.energy(),1)[0];
    require(energy>0. && std::isfinite(energy+shear+p),"invalid moving slit state");
    return {p/(12.*scale),shear/(2.*std::abs(odd)*scale),energy,copy(v.alpha,1)[0]};
}

void manufactured(int n,int steps,int interval,double R,bool alternate,bool band,
                  double support=.45,double dt=.0001,bool oscillate=false) {
    using Clock=std::chrono::steady_clock;
    Profile data{{.17231,steps*dt,oscillate},alternate};
    // In the reversal study, keep the wall interval no thicker than
    // one refined background cell. The translating controls retain
    // their fixed physical interval across mesh resolutions.
    double width=oscillate?std::min(.042,.5/n):.042;
    Grid<double> mesh(n,band,width);
    TranslatingTip<double> flow(mesh.layers(R),{visc,0.},true,true,support);
    mesh.build(flow,data,true);
    auto initial=measure(flow,data),last=initial;
    double peakP=initial.p,peakT=initial.tau,energy=0.,gap=0.,advance=0.,transfer=0.;
    int updates=0;
    for(int i=1;i<=steps;i++) {
        auto start=Clock::now();
        flow.step(data,dt);
        gpu::check(cudaDeviceSynchronize(),"finish slit stage");
        advance+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if(!interval || i%interval)continue;
        auto old=measure(flow,data);
        start=Clock::now();
        mesh.build(flow,data,false);
        gpu::check(cudaDeviceSynchronize(),"change slit octree");
        transfer+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        ++updates;
        last=measure(flow,data);
        for(int j=0;j<tipCount;j++)require(old.alpha[j]==last.alpha[j],"tip strength changed at rezone");
        auto r=copy(flow.report(),1)[0];
        for(int j=0;j<3;j++)gap=std::max(gap,std::abs(r.remainingGap[j]));
        energy=std::max(energy,std::abs(last.energy/old.energy-1.));
        peakP=std::max({peakP,old.p,last.p});
        peakT=std::max({peakT,old.tau,last.tau});
        std::cout<<"cut="<<i<<" p="<<old.p<<" -> "<<last.p<<" tau="<<old.tau<<" -> "<<last.tau
                 <<" E_ratio="<<last.energy/old.energy<<" groups="<<flow.coupling().space.domain.count<<'\n';
    }
    if(!interval || steps%interval)last=measure(flow,data);
    peakP=std::max(peakP,last.p);peakT=std::max(peakT,last.tau);
    std::cout<<"n="<<n<<" steps="<<steps<<" cuts="<<updates<<" dt="<<dt<<" support="<<support
             <<" width="<<width<<" R="<<R<<" alternate="<<alternate<<" oscillate="<<oscillate
             <<" band="<<band<<" p0="<<initial.p<<" tau0="<<initial.tau<<" p="<<last.p<<" tau="<<last.tau
             <<" peak_p="<<peakP<<" peak_tau="<<peakT<<" gap="<<gap<<" dE="<<energy
             <<" step_ms="<<advance/steps<<" cut_ms="<<(updates?transfer/updates:0.)<<'\n';
    require(gap<1.e-10 && peakP<1. && peakT<1.,"nonconservative rezone or unstable loads");
    if(R==radius && !alternate)
        require(last.p<.005 && last.tau<.001 && energy<.001,"transport of representable slit mode");
    if(oscillate)
        require(peakP<.04 && peakT<.005 && energy<1.e-4 && last.p<.01 && last.tau<.003,
                "oscillating slit loads");
}

}

int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(9);
    if((argc==4 || argc==5) && std::string_view(argv[1])=="oscillate") {
        int n=std::stoi(argv[2]),interval=std::stoi(argv[3]);
        int steps=argc==5?std::stoi(argv[4]):160;
        if(n<4 || interval<0 || steps<1)throw std::invalid_argument("invalid grid, steps or interval");
        manufactured(n,steps,interval,.17,true,true,.45,.016/steps,true);
        return 0;
    }
    if(argc>=5 && argc<=7 && std::string_view(argv[1])=="spectrum") {
        spectrum(std::stoi(argv[2]),std::stod(argv[3]),std::stod(argv[4]),
                 argc>=6?std::stod(argv[5]):.042,argc==7?std::stod(argv[6]):.235);
        return 0;
    }
    if(argc==1) {
        manufactured(8,12,3,radius,false,false);
        derivatives();
        return 0;
    }
    if(argc!=9)throw std::invalid_argument("expected n steps interval radius alternate band support dt");
    int n=std::stoi(argv[1]),steps=std::stoi(argv[2]),interval=std::stoi(argv[3]);
    if(n<4 || steps<1 || interval<0)throw std::invalid_argument("invalid grid, steps or interval");
    manufactured(n,steps,interval,std::stod(argv[4]),std::stoi(argv[5]),std::stoi(argv[6]),
                 std::stod(argv[7]),std::stod(argv[8]));
    return 0;
} catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
