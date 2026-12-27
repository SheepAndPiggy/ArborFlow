#include <diffibm/three/section.cuh>
#include "three/forest.cuh"
#include "three/ibm.cuh"
#include "three/wall_trace.cuh"
#include "check.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <vector>
#include <string_view>

using namespace diffibm::three;
using diffibm::Dual;

namespace {
constexpr double wave=2*pi, amplitude=.125, nu=.01;
constexpr int samples=256;

// A sheet spans the x,z directions. The fluid is a periodic column
// s=(y-Y(t)) mod 1. Its two endpoints have independent tangential stress.
template<class T> struct Polynomial {
    T f,d,dd,ddd;
};
template<class T>
__device__ Polynomial<T> polynomial(T s) {
    // s^2(1-s)^3 and its first three derivatives
    return {s*s*(1-s)*(1-s)*(1-s), s*(2+s*(-9+s*(12-5*s))),
            2+s*(-18+s*(36-20*s)), -18+s*(72-60*s)};
}

template<class T> struct State {
    Vec<T> velocity,source;
    T pressure;
};
template<class T>
__device__ State<T> exact(double x,T s,double t,T speed,T acceleration) {
    // H(s)=F(1-s). Use a streamfunction to make the exact field solenoidal.
    auto f=polynomial(s),h=polynomial<T>(1-s);
    double a=sin(wave*(x-t)), b=cos(wave*(x-t));
    T psi=f.f*a+h.f*b, u=f.d*a-h.d*b, v=-wave*(f.f*b-h.f*a);
    T ut=f.d*b+h.d*a,uy=f.dd*a+h.dd*b;
    // u_t+u.grad(u)+grad(p)-nu*laplace(u) on the smooth open interval.
    // Motion terms cancel between d_t, transport and p_y. No delta force.
    T gx=wave*(u-1)*ut+v*uy-wave*amplitude*(1-2*s)*a
         -nu*(f.ddd*a-h.ddd*b-wave*wave*u);
    T gy=wave*wave*(u-1)*psi-wave*v*ut-2*amplitude*b
         +nu*(wave*(f.dd*b-h.dd*a)+wave*wave*v);
    return {{u,v+speed,0},{gx,gy,0},amplitude*(1-2*s)*b-acceleration*(s-.5)};
}

template<class T>
__global__ void forcing(Grid g,Body body,const Frame* frame,double dt,const int* step,
                        Vec<T>* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*g.count) return;
    auto p=g.cells[k/nodes].node(k%nodes);
    T s=p.y-(step ? scalar<T>(frame->center.y) : T(body.origin.y));
    s=s-floor(value(s));
    if(step) out[k]=out[k]+exact(p.x,s,dt*(*step),T(0),T(0)).source;
    else out[k]=exact(p.x,s,0,scalar<T>(body.heave)*wave,T(0)).velocity;
}
template<class T>
void initial(Grid g,const Options& o,Vec<T>* out) {
    forcing<<<blocks(g.count*nodes),threads>>>(g,o.body,nullptr,o.dt,nullptr,out);
}
template<class T>
void source(Grid g,const Options& o,const Frame* frame,const int* step,Vec<T>* rhs) {
    forcing<<<blocks(g.count*nodes),threads>>>(g,o.body,frame,o.dt,step,rhs);
}
template<class T>
__global__ void sheet(Grid g,const Frame* f,double eps,Boundary<T>* band) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*g.count) return;
    T d=g.cells[k/nodes].node(k%nodes).y-scalar<T>(f->center.y);
    d=d-nearbyint(value(d));
    Boundary<T> b{};
    b.wall.y=scalar<T>(f->velocity.y);
    b.normal.y=1.;
    band[k]=membraneMoments(b,d,eps);
}
template<class T>
void boundary(Grid g,const Frame* f,double eps,const int*,double,Boundary<T>* b) {
    sheet<<<blocks(g.count*nodes),threads>>>(g,f,eps,b);
}

struct Sample {
    Dual p,shear;
    double flux,valid;
    Dual zero{};
};

// Numerical differentiation of the smooth strong form at fixed spatial
// points. This catches a missed frame velocity or acceleration in g.
__device__ State<double> moving(double x,double y,double t) {
    double a=.027;
    return exact(x,y-a*sin(wave*t),t,a*wave*cos(wave*t),-a*wave*wave*sin(wave*t));
}
__global__ void verifySource(double* error) {
    int i=threadIdx.x;
    double x=(i+.3)/32,y=.1+.8*(i%11)/11,t=.17+.07*(i%7),h=.0002;
    auto mid=moving(x,y,t);
    Point rhs{};
    double div=0;
    for(int a=0;a<3;a++) {
        Point grad{},lap{};
        double dp=0;
        for(int j=-2;j<=2;j++) {
            double d=h*j;
            auto r=moving(x+(a==0 ? d : 0),y+(a==1 ? d : 0),t+(a==2 ? d : 0));
            double w=j*(abs(j)==1 ? 8. : -.5)/(12*h);
            grad=grad+r.velocity*w;
            dp+=r.pressure*w;
            lap=lap+r.velocity*((j==0 ? -30. : abs(j)==1 ? 16. : -1.)/(12*h*h));
        }
        if(a==2) rhs=rhs+grad;
        else {
            div+=grad[a];
            rhs=rhs+grad*mid.velocity[a]-lap*nu;
            rhs[a]+=dp;
        }
    }
    error[i]=fabs(div)+sqrt(dot(rhs-mid.source,rhs-mid.source));
}

template<class T>
__global__ void observe(TraceData<T> data,const Vec<T>* u,const Vec<T>* flux,
                        const Frame* f,double time,Sample* out) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/8;
    if(i>=2*samples) return;
    int sign=i<samples ? 1 : -1;
    double x=(i%samples+.307)/samples;
    Boundary<T> b{};
    b.normal.y=double(sign);
    auto y=scalar<T>(f->center.y);
    Vec<T> mid{x,y,.411};
    auto pos=mid+b.normal*membraneOffset(data.epsilon);
    // Use only the prescribed body force, never the exact pressure,
    // shear or normal pressure derivative in this reconstruction.
    TraceMotion motion{};
    motion.frame=f;
    motion.nu=nu;
    motion.drive.y=exact(x,sign>0 ? 0. : 1.,time,0.,0.).source.y;
    Vec<T> traction;
    auto wall=wall_trace::atFoot<true>(data,b,pos,u,motion,&traction);
    if(threadIdx.x%8) return;
    // Evaluate the actual RT1 field in the leaf containing the material
    // point, without averaging or extrapolating over the two surfaces.
    auto g=data.grid;
    auto p=value(mid);
    unsigned n=g.roots<<(g.unitLevel-1);
    int c=octree::findLeaf(g.codes,g.count,morton::encode(unsigned(n*p.x),unsigned(n*p.y),unsigned(n*p.z)));
    auto s=(p-g.cells[c].lo)*(1./g.cells[c].h);
    auto m=evaluateQ2(flux+nodes*c,Vec<T>{s.x,s.y,s.z});
    out[i]={Dual(wall.pressure),Dual(traction.x),value(m.y)-f->velocity.y.v,wall.valid};
}

// Independently package the two manufactured lines for the same
// device postprocessor used by material probes. Repeat the first point
// one wavelength farther along to include the periodic interval.
__global__ void line(const Sample* samplesIn,int sign,SurfaceSample<Dual>* line,
                     double* s,SectionReference<Dual>* ref) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>samples) return;
    auto a=samplesIn[i%samples];
    if(!i) *ref={0.,1.,1.};
    s[i]=(i+.307)/samples;
    line[i]={a.p,{a.shear,0,0},{0,double(sign),0},{s[i],0,0},0,a.valid,a.valid};
}
void checkLines(const Sample* input,std::vector<Sample>& rows) {
    gpu::DeviceArray<SurfaceSample<Dual>> lineData(samples+1);
    gpu::DeviceArray<SectionReference<Dual>> ref(1);
    gpu::DeviceArray<double> s(samples+1);
    gpu::DeviceArray<WallCoefficients<Dual>> values(samples+1);
    gpu::DeviceArray<FrictionZero<Dual>> crossings(samples+1);
    for(int k=0;k<2;k++) {
        line<<<blocks(samples+1),threads>>>(input+k*samples,k ? -1 : 1,lineData.data(),s.data(),ref.data());
        sectionCoefficients(lineData.data(),s.data(),samples+1,ref.data(),values.data());
        frictionZeros(values.data(),s.data(),samples+1,crossings.data());
        auto roots=crossings.download();
        for(int j=0;j<samples;j++) {
            auto& a=rows[j+k*samples];
            double l=a.shear.v,r=rows[(j+1)%samples+k*samples].shear.v;
            if(l*r<0) {
                require(roots[j].kind.v==(r>0 ? 1 : -1) && roots[j].regular.v,"friction direction");
                double x=(j+.307+l/(l-r))/samples;
                closeTo(roots[j].station.v,x,1.e-13,"friction root");
                a.zero=roots[j].station;
            } else if(l && r) require(!roots[j].kind.v,"false friction root");
        }
    }
}

template<class T>
std::vector<Sample> run(int n,int steps,double phase,Dual heave,int mode,double end=0.025) {
    Options cfg;
    cfg.grid={n/4,3,3};
    cfg.body.origin.y=.5+phase/n;
    cfg.body.heave=heave;
    cfg.body.speed=cfg.body.spin=cfg.body.stretch=0;
    cfg.viscosity=nu;
    cfg.wale=0;
    cfg.membrane=true;
    cfg.membraneShift=mode>=2;
    cfg.membraneMoment=mode==3;
    cfg.dt=end/steps;
    cfg.probeGap=2.5;
    // Use a real refined ArborMesh tree. Hold the layout fixed during the
    // short test to avoid mixing temporal, remap and boundary errors.
    mesh::Geometry shape;
    for(int i=0;i<4;i++) shape.positions.push_back({double(i%2),cfg.body.origin.y,double(i/2)});
    shape.triangles={{0,2,1},{1,2,3}};
    surface::SurfaceData surface;
    surface.build(shape,{},false);
    Forest forest(cfg.grid);
    forest.update(surface.view());
    Solver<T> solver(cfg,forest.mesh(),initial<T>,boundary<T>,{},{},source<T>);
    solver.advance(steps);
    auto report=solver.report();
    if(!report.finite || report.pressure.failures || !(report.fluxDivergence<1.e-7) || !report.mortars) {
        std::cerr<<"n="<<n<<" finite="<<report.finite<<" weak="<<report.weakDivergence
                 <<" flux_div="<<report.fluxDivergence<<" failures="<<report.pressure.failures
                 <<" max_it="<<report.pressure.maximum<<" mortars="<<report.mortars
                 <<" speed="<<report.maxSpeed<<'\n';
        throw std::runtime_error("invalid two-sided projection");
    }
    auto g=solver.grid();
    double eps=cfg.kernelCells()/n;
    gpu::DeviceArray<int> step(1);
    gpu::check(cudaMemcpy(step.data(),&steps,sizeof(int),cudaMemcpyHostToDevice),"observation step");
    gpu::DeviceArray<Frame> frame(1);
    setFrame(cfg.body,step.data(),cfg.dt,frame.data());
    gpu::DeviceArray<T> support(g.count),p(g.count*nodes),mean(1);
    gpu::DeviceArray<PressureMoment<T>> partial;
    solver.pressureField(p.data());
    fluidSupport(g,eps,solver.boundary(),support.data());
    fluidPressureReference(g,solver.boundary(),p.data(),partial,mean.data());
    TraceData<T> data{g,n,eps,cfg.probeGap,p.data(),support.data(),nullptr,mean.data(),mode ? membraneOffset(eps) : 0.};
    gpu::DeviceArray<Sample> rows(2*samples);
    observe<<<blocks(2*samples*8),threads>>>(data,solver.projected(),solver.transportFlux(),
                                            frame.data(),report.time,rows.data());
    auto results=rows.download();
    checkLines(rows.data(),results);
    double dp=0,ddp=0,flux=0,tau[2]{},pres[2]{};
    double acc=-heave.v*wave*wave*sin(wave*report.time);
    double dacc=-heave.d*wave*wave*sin(wave*report.time);
    for(int j=0;j<samples;j++) {
        double theta=wave*((j+.307)/samples-report.time);
        double jump=2*amplitude*cos(theta)+acc;
        for(int k=0;k<2;k++) {
            auto a=results[j+k*samples];
            double shear=2*nu*(k ? -cos(theta) : sin(theta));
            require(a.valid && std::isfinite(a.p.v+a.p.d+a.shear.v+a.shear.d+a.flux),
                    "missing or nonfinite sheet sample");
            tau[k]+=std::pow((a.shear.v-shear)/(2*nu),2)/samples;
            pres[k]+=std::pow((a.p.v-(k ? -.5 : .5)*jump)/amplitude,2)/samples;
            flux=std::max(flux,std::abs(a.flux));
        }
        dp+=std::pow((results[j].p.v-results[j+samples].p.v-jump)/(2*amplitude),2)/samples;
        ddp+=std::pow(results[j].p.d-results[j+samples].p.d-dacc,2)/samples;
    }
    // Signed zero locations via bracketed linear interpolation, without
    // using the exact phase in the search. Include the periodic segment.
    double zeroMax[2]{};
    int roots[2]{};
    for(int k=0;k<2;k++) for(int j=0;j<samples;j++) {
        double f=results[j+k*samples].shear.v;
        double h=results[(j+1)%samples+k*samples].shear.v;
        if((f<0)==(h<0)) continue;
        double x=(j+.307+f/(f-h))/samples;
        double err=std::abs(std::remainder(x-report.time-k*.25,.5));
        zeroMax[k]=std::max(zeroMax[k],err);
        ++roots[k];
    }
    std::cout<<std::setprecision(9)<<"mode="<<mode<<" n="<<n<<" steps="<<steps<<" time="<<report.time
             <<" Y0="<<cfg.body.origin.y<<" A="<<heave.v<<" leaves="<<g.count
             <<" flux_div="<<report.fluxDivergence<<" normal_max="<<flux
             <<" p+="<<sqrt(pres[0])<<" p-="<<sqrt(pres[1])<<" jump="<<sqrt(dp)
             <<" tau+="<<sqrt(tau[0])<<" tau-="<<sqrt(tau[1]);
    for(int k=0;k<2;k++)
        std::cout<<(k ? " roots-=" : " roots+=")<<roots[k]<<(k ? " dx-=" : " dx+=")<<zeroMax[k];
    if constexpr(std::is_same_v<T,Dual>) std::cout<<" djump_abs="<<sqrt(ddp);
    std::cout<<std::endl;
    if constexpr(std::is_same_v<T,Dual>) {
        require(roots[0]==2 && roots[1]==2 && std::max(zeroMax[0],zeroMax[1])<.005 &&
                flux<1.e-7,"sheet signed roots and impermeability");
        if(cfg.membraneMoment)
            require(sqrt(dp)<.015 && sqrt(tau[0])<.02 && sqrt(tau[1])<.02,"membrane moment accuracy");
        require(sqrt(dp)<.05 && sqrt(ddp)<.15,"physical pressure jump and sensitivity");
        for(int k=0;k<2;k++) require(sqrt(tau[k])<.065 && sqrt(pres[k])<.07,"sheet traction");
    }
    return results;
}
}

int main(int argc,char** argv) try {
    bool moment=argc==2 && std::string_view(argv[1])=="--moment";
    int n=argc>1 && !moment ? std::stoi(argv[1]) : 32;
    require(n>=24 && n<=1024 && n%4==0,"sheet resolution");
    int steps=argc>2 ? std::stoi(argv[2]) : (n/4)*(n/4);
    double phase=argc>3 ? std::stod(argv[3]) : .17;
    double a=argc>4 ? std::stod(argv[4]) : .0125;
    require(steps>0 && std::isfinite(a) && std::abs(phase)<=1,
            "sheet parameters");
    int mode=argc>5 ? std::stoi(argv[5]) : moment ? 3 : 2;
    require(mode>=0 && mode<=3,"invalid recovery mode");
    if(argc>1 && !moment) {
        run<double>(n,steps,phase,a,mode);
        return 0;
    }
    gpu::DeviceArray<double> errorDevice(32);
    verifySource<<<1,32>>>(errorDevice.data());
    double worst=0;
    for(double e:errorDevice.download()) {
        require(e<5.e-9,"sheet manufactured source");
        worst=std::max(worst,e);
    }
    std::cout<<"source_stencil_max="<<worst<<std::endl;
    constexpr double h=1.e-6;
    auto ad=run<Dual>(n,steps,phase,{a,1},mode);
    auto lo=run<double>(n,steps,phase,a-h,mode);
    auto hi=run<double>(n,steps,phase,a+h,mode);
    double error[2]{},base[2]{};
    for(size_t i=0;i<ad.size();i++) for(int j=0;j<2;j++) {
        auto get=[j](const Sample& s) { return j ? s.shear : s.p; };
        double fd=(get(hi[i]).v-get(lo[i]).v)/(2*h);
        base[j]+=fd*fd;
        error[j]+=std::pow(get(ad[i]).d-fd,2);
    }
    double err=0;
    int roots=0;
    for(size_t i=0;i<ad.size();i++) if(ad[i].zero.v) {
        require(lo[i].zero.v && hi[i].zero.v,"friction bracket changed");
        double fd=(hi[i].zero.v-lo[i].zero.v)/(2*h);
        err=std::max(err,fabs(fd-ad[i].zero.d));
        ++roots;
    }
    std::cout<<"signed_roots="<<roots<<" AD_absolute="<<err<<std::endl;
    require(roots==4 && err<1.e-5,"friction zero tangent");
    for(int j=0;j<2;j++) {
        double relative=sqrt(error[j]/base[j]);
        std::cout<<(j ? "shear" : "pressure")<<" AD_relative="<<relative<<std::endl;
        require(relative<1.e-4,"sheet amplitude tangent");
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
