#include "sheet_exact.cuh"
#include "three/forest.cuh"
#include "three/ibm.cuh"
#include "three/membrane.cuh"
#include "three/wall_trace.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>
#include <vector>

using namespace arborflow::three;
using arborflow::Dual;
namespace {
using namespace sheet_case;
// A material point at z=0 follows Frame.center.y. The rest of the
// sheet changes amplitude, period one in z, with V=(0,a'(t) cos(kz),0).
constexpr double centre=.5053125;
constexpr int nz=12,sz=nz*samples;
template<class T> struct Shape {
    T a,speed,acc;
    __device__ T c(T z) const {return scalar<T>(arborflow::cosine(Dual(z)*wave));}
    __device__ T s(T z) const {return scalar<T>(arborflow::sine(Dual(z)*wave));}
    __device__ T height(T z) const {return centre+a*c(z);}
    __device__ T slope(T z) const {return -wave*a*s(z);}
};
template<class T> __device__ Shape<T> body(const Frame& f) {
    return {scalar<T>(f.center.y)-centre,scalar<T>(f.velocity.y),scalar<T>(f.heaveAcceleration)};
}
template<class T>
__device__ State<T> wavy(double x,T s,double z,double t,Shape<T> b) {
    T speed=b.speed*cos(wave*z),acc=b.acc*cos(wave*z);
    auto r=exact(x,s,t,speed,acc);
    double sine=sin(wave*(x-t)),cosine=cos(wave*(x-t));
    T q=b.slope(z),r2=-wave*wave*b.a*cos(wave*z),accZ=-wave*b.acc*sin(wave*z);
    auto f=polynomial<T>(s),h=polynomial<T>(1.-s);
    T us=f.dd*sine+h.dd*cosine,vs=-wave*(f.d*cosine+h.d*sine);
    T uss=f.ddd*sine-h.ddd*cosine,vss=-wave*(f.dd*cosine-h.dd*sine);
    // The z terms of the Eulerian Laplacian and pressure derivative.
    r.source.x=r.source.x-nu*(uss*q*q-us*r2);
    r.source.y=r.source.y-nu*(vss*q*q-vs*r2-wave*wave*speed);
    r.source.z=q*(2.*amplitude*cosine+acc)-accZ*(s-.5);
    return r;
}
template<class T>
__global__ void fill(Grid g,Body b,const Frame* f,double dt,const int* step,Vec<T>* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*g.count) return;
    auto p=g.cells[k/nodes].node(k%nodes);
    Shape<T> v=f?body<T>(*f):Shape<T>{b.origin.y-centre,scalar<T>(b.heave)*wave,0.};
    T s=p.y-v.height(p.z);
    s=s-floor(value(s));
    auto q=wavy(p.x,s,p.z,step?dt*(*step):0.,v);
    if(step) out[k]=out[k]+q.source;
    else out[k]=q.velocity;
}
template<class T>
void initial(Grid g,const Options& o,Vec<T>* u) {
    fill<<<blocks(g.count*nodes),threads>>>(g,o.body,nullptr,o.dt,nullptr,u);
}
template<class T>
void source(Grid g,const Options& o,const Frame* frame,const int* step,Vec<T>* rhs) {
    fill<<<blocks(g.count*nodes),threads>>>(g,o.body,frame,o.dt,step,rhs);
}
template<class T>
__global__ void mask(Grid g,const Frame* f,double eps,Boundary<T>* band) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*g.count) return;
    auto p=g.cells[k/nodes].node(k%nodes);
    auto b=body<Dual>(*f);
    Boundary<T> w{};
    w.wall.y=scalar<T>(b.speed*cos(wave*p.z));
    if(fabs(p.y-centre)>.21) {
        band[k]=moments(w,T(.2),eps);
        return;
    }
    // Nearest-point normal equation in the band. Differentiate the
    // converged stationarity condition instead of the iteration count.
    double z=p.z;
    for(int j=0;j<7;j++) {
        double u=wave*z,dis=centre+b.a.v*cos(u)-p.y,slope=-wave*b.a.v*sin(u);
        z-=(z-p.z+dis*slope)/(1.+slope*slope-dis*wave*wave*b.a.v*cos(u));
    }
    auto y=b.height(z),slope=b.slope(z);
    auto eq=z-p.z+(y-p.y)*slope;
    Dual q{z,-eq.d/(1.+slope.v*slope.v-(y.v-p.y)*wave*wave*b.a.v*cos(wave*z))};
    auto s=b.slope(q),m=root(1.+s*s);
    auto n=Tangent{0.,1./m,-s/m};
    w.normal=convert<T>(n);
    T grad=scalar<T>(-wave*b.speed*sin(wave*p.z));
    w.gradient.y=grad*w.normal.z;
    w.strain={0,w.gradient.y,grad*w.normal.y};
    band[k]=membraneMoments(w,scalar<T>((p.y-b.height(q))*m),eps);
}
template<class T>
void boundary(Grid g,const Frame* f,double eps,const int*,double,Boundary<T>* b) {
    mask<<<blocks(g.count*nodes),threads>>>(g,f,eps,b);
}
__device__ State<double> moving(Point p,double t) {
    double a=.031;
    Shape<double> f{.019+a*sin(wave*t),a*wave*cos(wave*t),-a*wave*wave*sin(wave*t)};
    return wavy(p.x,p.y-f.height(p.z),p.z,t,f);
}
__global__ void verifySource(double* errors) {
    int i=threadIdx.x;
    Point p{(i+.3)/64, .57+.84*(i%11)/11, (i%17+.11)/17};
    double t=.08+.07*(i%7),h=.0002;
    auto mid=moving(p,t);
    Point rhs{};
    double div=0;
    for(int a=0;a<4;a++) {
        Point grad{},lap{};
        double dp=0;
        for(int j=-2;j<=2;j++) {
            Point x=p;
            if(a<3) x[a]+=h*j;
            auto r=moving(x,t+(a==3?j*h:0.));
            double w=j*(abs(j)==1?8.:-.5)/(12*h);
            grad=grad+r.velocity*w;
            dp+=r.pressure*w;
            lap=lap+r.velocity*((j==0?-30.:abs(j)==1?16.:-1.)/(12*h*h));
        }
        if(a==3) rhs=rhs+grad;
        else {
            div+=grad[a];
            rhs=rhs+grad*mid.velocity[a]-lap*nu;
            rhs[a]+=dp;
        }
    }
    errors[i]=fabs(div)+sqrt(dot(rhs-mid.source,rhs-mid.source));
}
struct Sample {Dual p,tau;double flux,defect;bool valid;};
template<class T>
__global__ void observe(TraceData<T> d,const Vec<T>* u,const Vec<T>* flux,const Frame* frame,
                        double time,Sample* out) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/8;
    if(i>=2*sz) return;
    double sign=i<sz?1.:-1.;
    double x=(i%samples+.307)/samples,z=(i/samples%nz+.217)/nz;
    auto b=body<T>(*frame);
    auto slope=b.slope(z),m=root(T(1.)+slope*slope);
    Vec<T> foot{x,b.height(z),z},n{T(0.),sign/m,-sign*slope/m};
    double h=1./d.resolution,r=d.epsilon+h*d.gap+d.shift;
    auto src=wavy(x,T(sign>0?0.:1.),z,time,b).source;
    auto A=b.acc*cos(wave*z),V=b.speed*cos(wave*z);
    bool ok=true;
    Vec<T> val[3];
    for(int j=0;j<3;j++){
        auto q=foot+n*(r+j*h);
        auto a=interpolate<T,true>(d.grid,d.resolution,u,q,d.support,ok);
        a.y=a.y-b.speed*b.c(q.z);
        val[j]=a*(1./(r+j*h));
    }
    // Supply only the wall acceleration and prescribed body source.
    // For the relative field the first normal derivative vanishes.
    // Add nu*Laplacian(V) to account for the non-affine extension.
    T un0=dot(n,val[0])/r,un1=dot(n,val[1])/(r+h);
    T gn=dot(n,src)-n.y*(A+nu*wave*wave*V)+2.*nu*(un0+(un0-un1)*(r/h));
    auto p=wall_trace::trace(d,PressureSite<T>{foot,n,gn});
    T tau=wallSlope(val[0],val[1],val[2],r/h).x*nu;
    if(threadIdx.x%8) return;
    auto g=d.grid;
    auto pt=value(foot);
    unsigned m0=g.roots<<(g.unitLevel-1);
    int c=octree::findLeaf(g.codes,g.count,morton::encode(unsigned(m0*x),unsigned(m0*pt.y),unsigned(m0*z)));
    auto s=(pt-g.cells[c].lo)*(1./g.cells[c].h);
    auto q=evaluateQ2(flux+nodes*c,Vec<T>{s.x,s.y,s.z});
    // The y-component of the RT1 advector is only linear in z. Check
    // the true material velocity and its local linear projection.
    T linear=0.;
    for(int j=0;j<3;j++) {
        double w=weight(j)+(s.z-.5)*(j-1);
        linear=linear+b.speed*(w*cos(wave*(g.cells[c].lo.z+.5*j*g.cells[c].h)));
    }
    out[i]={Dual(p.pressure),Dual(tau),value(dot(q,n)-n.y*V),
            value(dot(q,n)-n.y*linear),p.valid==1. && ok};
}
template<class T>
std::vector<Sample> run(int n,int steps,int layers,double gap,double bias,Dual heave,int method,double end) {
    Options o;
    o.grid={n/4,3,unsigned(layers)};
    o.body.origin.y=centre+bias;
    o.body.heave=heave;
    o.body.speed=o.body.spin=o.body.stretch=0.;
    o.viscosity=nu; o.wale=0.;
    o.membrane=o.membraneShift=true;
    o.membraneMoment=method==3;
    o.dt=end/steps;
    o.probeGap=gap;
    mesh::Geometry s;
    for(int j=0;j<=n;j++) {
        double z=j/double(n),y=centre+bias*cos(wave*z);
        s.positions.push_back({0,y,z});
        s.positions.push_back({1,y,z});
        if(j) {
            unsigned k=2*j-2;
            s.triangles.push_back({k,k+2,k+1});
            s.triangles.push_back({k+1,k+2,k+3});
        }
    }
    surface::SurfaceData surf;
    surf.build(s,{},false);
    Forest forest(o.grid);
    forest.update(surf.view());
    Solver<T> solver(o,forest.mesh(),initial<T>,boundary<T>,{},{},source<T>);
    solver.advance(steps);
    auto report=solver.report();
    auto g=solver.grid();
    std::cout<<std::setprecision(9)<<std::unitbuf<<"n="<<n<<" steps="<<steps<<" T="<<end<<" layers="<<layers<<" gap="<<gap<<" mode="<<method
             <<" bias="<<bias<<" a="<<heave.v<<" leaves="<<g.count<<" weak="<<report.fluxDivergence
             <<" it="<<report.pressure.maximum<<" fails="<<report.pressure.failures;
    if(!report.finite || report.pressure.failures || !(report.fluxDivergence<1.e-7) || !report.mortars) {
        std::cout<<" maxv="<<report.maxSpeed<<'\n';throw std::runtime_error("bad wavy sheet");
    }
    double eps=o.kernelCells()/n;
    gpu::DeviceArray<int> step(1);
    step.upload(&steps,1);
    gpu::DeviceArray<Frame> frame(1);
    setFrame(o.body,step.data(),o.dt,frame.data());
    gpu::DeviceArray<T> support(g.count),p(g.count*nodes),mean(1);
    gpu::DeviceArray<PressureMoment<T>> tmp;
    solver.pressureField(p.data());
    fluidSupport(g,eps,solver.boundary(),support.data());
    fluidPressureReference(g,solver.boundary(),p.data(),tmp,mean.data());
    auto u=solver.projected();
    gpu::DeviceArray<Vec<T>> unscaled;
    if(o.membraneMoment) {
        int count=g.count*nodes;
        gpu::DeviceArray<double> w(count);
        gpu::DeviceArray<T> scale(count);
        unscaled.resizeDiscard(count);
        w.fillBytes(0);
        sheet::prepare(g,solver.boundary(),eps,true,scale.data(),w.data(),nullptr);
        sheet::recoverProjection(count,solver.boundary(),scale.data(),u,unscaled.data());
        u=unscaled.data();
    }
    TraceData<T> data{g,n,eps,gap,p.data(),support.data(),nullptr,mean.data(),membraneOffset(eps)};
    gpu::DeviceArray<Sample> rows(2*sz);
    observe<<<blocks(2*sz*8),threads>>>(data,u,solver.transportFlux(),frame.data(),report.time,rows.data());
    auto z=rows.download();
    double et[2]{},e[2]{},ep=0,ed=0,etd=0,leak=0,defect=0,pos=0;
    int roots=0,missing=0;
    double a=bias+heave.v*sin(wave*end),da=heave.d*sin(wave*end);
    for(int i=0;i<sz;i++) {
        double x=(i%samples+.307)/samples,ang=wave*(x-end),zs=(i/samples+.217)/nz;
        double c=cos(wave*zs),s=sin(wave*zs);
        double jump=2*amplitude*cos(ang)-heave.v*wave*wave*sin(wave*end)*c;
        double dj=-heave.d*wave*wave*sin(wave*end)*c;
        double m=hypot(1,wave*a*s),dm=wave*wave*a*da*s*s/m;
        ep+=pow((z[i].p.v-z[i+sz].p.v-jump)/(2*amplitude),2)/sz;
        ed+=pow(z[i].p.d-z[i+sz].p.d-dj,2)/sz;
        for(int k=0;k<2;k++) {
            int j=i+sz*k;
            auto q=z[j],b=z[j-j%samples+(j+1)%samples];
            double coeff=(k?-cos(ang):sin(ang));
            et[k]+=pow(q.tau.v/(2*nu)-coeff*m,2)/sz;
            etd+=pow(q.tau.d/(2*nu)-coeff*dm,2)/(2*sz);
            e[k]+=pow((q.p.v-(k?-.5:.5)*jump)/amplitude,2)/sz;
            if(!q.valid || !std::isfinite(q.p.v+q.tau.v+q.flux+q.defect+q.p.d+q.tau.d)) ++missing;
            defect=std::max(defect,std::abs(q.defect));
            leak=std::max(leak,std::abs(q.flux));
            if(q.tau.v*b.tau.v<0) {
                ++roots;
                pos=std::max(pos,std::abs(std::remainder(x+q.tau.v/(q.tau.v-b.tau.v)/samples-end-.25*k,.5)));
            }
        }
    }
    std::cout<<" missing="<<missing<<" leak="<<leak<<" defect="<<defect<<" jump="<<sqrt(ep)<<" p+="<<sqrt(e[0])<<" p-="<<sqrt(e[1])
             <<" tau+="<<sqrt(et[0])<<" tau-="<<sqrt(et[1])<<" roots="<<roots<<" dx="<<pos;
    if constexpr(std::is_same_v<T,Dual>) std::cout<<" djump="<<sqrt(ed)<<" dtau="<<sqrt(etd);
    std::cout<<'\n';
    require(!missing,"incomplete curved wall samples");
    if constexpr(std::is_same_v<T,Dual>) {
        require(roots==4*nz && pos<.005,"curved sheet shear transitions");
        require(leak<3.e-4 && defect<3.e-6 && sqrt(ep)<.02 && sqrt(e[0])<.03 && sqrt(e[1])<.03,
                "curved sheet pressure or wall transport");
        require(sqrt(et[0])<.015 && sqrt(et[1])<.015,"curved sheet shear");
        require(sqrt(ed)<.1 && sqrt(etd)<.07,"curved sheet sensitivity");
    }
    return z;
}
}
int main(int argc,char** argv) try {
    gpu::DeviceArray<double> test(64);
    verifySource<<<1,64>>>(test.data());
    auto v=test.download();
    for(auto x:v) require(std::isfinite(x) && x<5.e-8,"3D strong form of bending sheet");
    std::cout<<"source="<<*std::max_element(v.begin(),v.end())<<'\n';
    constexpr double end=.025,bias=.02;
    if(argc>1) {
        require(argc==6,"usage: test_3d_wavy [n steps gap heave mode]");
        int n=std::stoi(argv[1]),steps=std::stoi(argv[2]),mode=std::stoi(argv[5]);
        double gap=std::stod(argv[3]),heave=std::stod(argv[4]);
        require(n>=24 && n%4==0 && steps>0 && std::abs(heave)<=.08 && (mode==2||mode==3),
                "invalid resolution, amplitude or membrane rule");
        run<double>(n,steps,3,gap,bias,heave,mode,end);
    } else {
        constexpr int n=32,steps=64,layers=3,method=3;
        constexpr double h=1.e-6,gap=2.5,heave=.025;
        auto z=run<Dual>(n,steps,layers,gap,bias,{heave,1.},method,end);
        auto l=run<double>(n,steps,layers,gap,bias,heave-h,method,end);
        auto r=run<double>(n,steps,layers,gap,bias,heave+h,method,end);
        for(int j=0;j<2;j++) {
            double error=0,norm=0;
            auto f=[j](const Sample& x){return j?x.tau:x.p;};
            for(int i=0;i<2*sz;i++) {
                double fd=(f(r[i]).v-f(l[i]).v)/(2*h);
                error+=pow(fd-f(z[i]).d,2);
                norm+=fd*fd;
            }
            std::cout<<(j?"shear ":"pressure ")<<"FD "<<sqrt(error/norm)<<'\n';
            require(sqrt(error/norm)<1.e-4,"curved sheet discrete tangent");
        }
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 1;
}
