#include "ring_fixture.cuh"
#include "three/sharp/affine.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <type_traits>
#include <utility>

using namespace sharp_test;
using arborflow::Dual;
namespace {
constexpr double inner=.1871,outer=.421,nu=.0012,wave=2.*pi;
constexpr double width=outer*outer-inner*inner,scale=4./(width*width);
__device__ double expT(double x){return exp(x);}
__device__ Dual expT(Dual x){return arborflow::exponential(x);}

// The reference velocity is a swirl with an axial through-flow.
// The wall moves by F = [a b; 0 1/a], with both a and b time dependent.
// Source derivatives below are independent of AffineStage and K.
template<class T> struct Swirl {
    T k,amplitude;
    __device__ AffinePose<T> pose(double t) const {
        T a=expT(k*t),b=amplitude*sin(wave*t),db=amplitude*(wave*cos(wave*t));
        AffinePose<T> m{};
        m.F.e[0].x=a;m.F.e[1]={b,1./a,0.};m.F.e[2].z=1.;
        m.Fdot.e[0].x=k*a;m.Fdot.e[1]={db,-k/a,0.};
        m.Fddot.e[0].x=k*k*a;m.Fddot.e[1]={-wave*wave*b,k*k/a,0.};
        m.shift={.05*t*t,-.11*t*t,0.};m.velocity={.1*t,-.22*t,0.};
        m.acceleration={.1,-.22,0.};
        return m;
    }
    __device__ T pressure(Vec<T> p,double t) const {
        T x=p.x-.5,y=p.y-.5;
        return (.3+.08*sin(5.*t))*(x*x-y*y+.3*x-.5*y+.06*radial::sine(wave*p.z));
    }
    __device__ Vec<T> gradient(Vec<T> p,double t) const {
        T a=expT(k*t),b=amplitude*sin(wave*t);
        T x=2.*(p.x-.5)+.3,y=-2.*(p.y-.5)-.5;
        return Vec<T>{x/a,a*y-b*x,.06*wave*radial::cosine(wave*p.z)}*(.3+.08*sin(5.*t));
    }
    __device__ T spin(T z,double t) const {
        return .22*(1.+.35*sin(7.*t))*(1.+.2*radial::cosine(wave*z));
    }
    __device__ double through(double t) const {return .045*(1.+.15*sin(3.*t));}
    __device__ Vec<T> relative(Vec<T> p,double t) const {
        T x=p.x-.5,y=p.y-.5,q=x*x+y*y;
        T f=scale*(q-inner*inner)*(outer*outer-q);
        T omega=spin(p.z,t);
        return Vec<T>{-omega*y,omega*x,through(t)}*f;
    }
    __device__ Vec<T> velocity(Vec<T> p,double t) const {
        T a=expT(k*t),b=amplitude*sin(wave*t),db=amplitude*(wave*cos(wave*t));
        auto v=relative(p,t);
        return {.1*t+k*a*(p.x-.5)+db*(p.y-.5)+a*v.x+b*v.y,
                -.22*t-k/a*(p.y-.5)+v.y/a,v.z};
    }
    __device__ Vec<T> force(Vec<T> p,double t) const {
        T a=expT(k*t),b=amplitude*sin(wave*t),db=amplitude*(wave*cos(wave*t));
        T x=p.x-.5,y=p.y-.5,q=x*x+y*y;
        T f=scale*(q-inner*inner)*(outer*outer-q),df=scale*(inner*inner+outer*outer-2.*q);
        T xx=1./(a*a)+b*b,xy=-a*b,yy=a*a;
        T rx=xx*x+xy*y,ry=xy*x+yy*y;
        T lap=2.*df*(xx+yy)-8.*scale*(x*rx+y*ry);
        T omega=spin(p.z,t),c=radial::cosine(wave*p.z),s=radial::sine(wave*p.z);
        T dz=-.044*wave*(1.+.35*sin(7.*t))*s;
        T dzz=-.044*wave*wave*(1.+.35*sin(7.*t))*c;
        T dt=.22*.35*7.*cos(7.*t)*(1.+.2*c);
        T spinRate=f*(dt+through(t)*f*dz)-nu*(omega*lap+dzz*f);
        T radialRate=-omega*omega*f*f;
        T ax=radialRate*x-spinRate*y+4.*nu*omega*df*ry;
        T ay=radialRate*y+spinRate*x-4.*nu*omega*df*rx;
        T az=.045*.15*3.*cos(3.*t)*f-nu*through(t)*lap;
        auto v=relative(p,t);
        return gradient(p,t)+Vec<T>{
            .1+k*k*a*x-wave*wave*b*y+2.*(k*a*v.x+db*v.y)+a*ax+b*ay,
            -.22+k*k/a*y-2.*k/a*v.y+ay/a,az};
    }
};

__global__ void checkPde(Swirl<double> data,double* errors) {
    int i=threadIdx.x;
    constexpr double h=1.e-4;
    double t=.13+.0002*i,r=inner+.01+(outer-inner-.02)*(i+.5)/threads;
    Point X{.5+r*cos(1.9*i),.5+r*sin(1.9*i),.037*i};
    auto u=data.velocity(X,t);
    auto rate=((data.velocity(X,t+h)-data.velocity(X,t-h))*8.-
               (data.velocity(X,t+2.*h)-data.velocity(X,t-2.*h)))*(1./(12.*h));
    auto a=exp(data.k*t),b=data.amplitude*sin(wave*t);
    Point direction[]={{1./a,0.,0.},{-b,a,0.},{0.,0.,1.}};
    auto position=[&](double time) {
        auto p=data.pose(time);
        return p.shift+p.F.world(X-Point{.5,.5,0.});
    };
    auto grid=((position(t+h)-position(t-h))*8.-(position(t+2.*h)-position(t-2.*h)))*(1./(12.*h));
    double div=0.;
    for(int j=0;j<3;j++) {
        auto d=direction[j]*h;
        auto v=data.velocity(X+d,t),w=data.velocity(X-d,t);
        auto y=data.velocity(X+d*2.,t),z=data.velocity(X-d*2.,t);
        auto dx=((v-w)*8.-(y-z))*(1./(12.*h));
        auto d2=((v+w)*16.-u*30.-(y+z))*(1./(12.*h*h));
        div+=dx[j];
        rate=rate+dx*(u[j]-grid[j])-d2*nu;
        rate[j]+=((data.pressure(X+d,t)-data.pressure(X-d,t))*8.-
                  (data.pressure(X+d*2.,t)-data.pressure(X-d*2.,t)))/(12.*h);
    }
    auto diff=rate-data.force(X,t);
    errors[i]=sqrt(dot(diff,diff)+div*div);
}
struct Error {
    double p,p0,g,g0,tau,tau0,area;
    long long side; // Keep the downloaded diagnostic free of trailing padding.
};
__global__ void sampleWall(Mesh<double> mesh,Swirl<double> data,double time,
                           const FaceLoad<double>* load,Error* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=mesh.faceCount)return;
    auto& f=mesh.faces[i];
    bool low=f.boundary==Boundary::Lower;
    error[i]={};
    if(!low && f.boundary!=Boundary::Upper)return;
    auto a=exp(data.k*time),b=data.amplitude*sin(wave*time),db=data.amplitude*wave*cos(wave*time);
    double sign=low?-1.:1.,r=low?inner:outer;
    double area=0.,p=0.,g=0.;
    Point tau{};
    for(int j=0;j<f.tiles*TriangleRule::count;j++) {
        auto q=f.samples[j];
        auto X=q.x;
        double x=X.x-.5,y=X.y-.5;
        Point N{sign*q.normal.x/a,sign*(a*q.normal.y-b*q.normal.x),0.};
        double square=dot(N,N),measure=sqrt(square);
        double omega=data.spin(X.z,time);
        Point w{-a*omega*y+b*omega*x,omega*x/a,data.through(time)};
        w=w*(sign*2.*r*scale*(outer*outer+inner*inner-2.*r*r));
        double s=a*(db-data.k*b);
        Point strain{2.*data.k*N.x+s*N.y,s*N.x-2.*data.k*N.y,0.};
        // On the wall grad(u) = Fdot F^-1 + w N^T with w.N=0.
        auto traction=(strain+w*square)*(-nu);
        tau=tau+(traction-N*(dot(traction,N)/square))*q.weight;
        g+=q.weight*dot(data.gradient(X,time),N);
        area+=q.weight*measure;
        p+=q.weight*measure*data.pressure(X,time);
    }
    auto diff=load[i].shear-tau*(1./area);
    double dp=load[i].pressure-p/area,dg=load[i].normalDerivative-g/area;
    error[i]={dp*dp*area,p*p/area,dg*dg*area,g*g/area,dot(diff,diff)*area,
              dot(tau,tau)/area,area,low?-1:1};
}

template<class T>
__global__ void sampleFlow(Space<T> s,const Field<T>* field,const AffineStage<T>* frame,
                           Swirl<T> data,double t,double2* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=s.domain.mesh.count)return;
    auto& piece=s.domain.mesh.cells[i];
    int c=s.domain.group[i];
    auto& a=s.mass[c];
    auto p=piece.centre;
    auto v=evaluate(field[c],a.chart.local(p),a.chart.grad,a.cubic).u;
    auto diff=frame->velocity(p,v)-data.velocity(p,t);
    auto ref=data.velocity(p,t)-frame->gridVelocity(p);
    error[i]={value(piece.volume*dot(diff,diff)),value(piece.volume*dot(ref,ref))};
}

template<class T> struct Result {
    std::vector<FaceLoad<T>> loads;
    std::vector<Vec<T>> velocity;
    std::vector<int> groups,wall;
    double error[2][3]{};
};

template<class T>
Result<T> run(int n,Swirl<T> data,int steps,double dt,bool predict=false) {
    auto setup=std::chrono::steady_clock::now();
    double h=.18/n;
    RingSpace<T> grid(n,2,.5,.5,{inner,inner+h,inner+3*h,outer-3*h,outer-h,outer},
                      true,n/2,.4,false,true);
    auto s=grid.s;
    auto& mesh=s.domain.mesh;
    arborflow::three::sharp::Gradient<T> matrix;
    auto op=matrix.build(s,true);
    AffineRings<T> flow(op,{nu,0.});
    if(predict)flow.enablePressurePrediction();
    flow.initialize(data,.141);
    gpu::check(cudaDeviceSynchronize(),"initialize affine vortex");
    int iterations=0,guesses=0;
    auto begin=std::chrono::steady_clock::now();
    for(int j=0;j<steps;j++) {
        flow.step(data,dt);
        iterations+=flow.stageIterations();guesses+=flow.predictedStages();
    }
    gpu::check(cudaDeviceSynchronize(),"affine step timing");
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    Loads<T> loads;
    flow.pressure(data,loads);
    auto faces=copy(mesh.faces,mesh.faceCount);
    Result<T> result;
    result.loads=copy(loads.faces(),mesh.faceCount);
    result.velocity=copy(flow.velocity(),s.domain.count*nodes);
    result.groups=copy(s.domain.group,mesh.count);
    for(int i=0;i<mesh.faceCount;i++)
        if(faces[i].boundary==Boundary::Lower || faces[i].boundary==Boundary::Upper)result.wall.push_back(i);
    if constexpr(std::is_same_v<T,double>) {
        auto cells=copy(loads.cells(),s.domain.count);
        auto groups=copy(s.domain.groups,s.domain.count);
        double balance=0.;
        for(std::size_t i=0;i<cells.size();i++)if(!groups[i].wall)
            for(int j=0;j<3;j++)balance=std::max(balance,std::abs(cells[i].body[j]-cells[i].rate[j]-cells[i].openFlux[j]-cells[i].wall[j]));
        gpu::DeviceArray<Field<T>> field(s.domain.count);
        reconstruct(s,flow.velocity(),field.data());
        gpu::DeviceArray<double2> points(mesh.count);
        gpu::DeviceArray<Error> error(mesh.faceCount);
        sampleFlow<<<blocks(mesh.count),threads>>>(s,field.data(),flow.frame(),data,flow.time(),points.data());
        sampleWall<<<blocks(mesh.faceCount),threads>>>(mesh,data,flow.time(),loads.faces(),error.data());
        gpu::check(cudaGetLastError(),"affine reference fields");
        double e=0.,ref=0.;
        for(auto v:points.download()){e+=v.x;ref+=v.y;}
        auto samples=error.download();
        std::cout<<"n="<<n<<" t="<<flow.time()<<" groups="<<s.domain.count<<" u="<<sqrt(e/ref)
                 <<" balance="<<balance<<" step_ms="<<ms/steps<<" it="<<double(iterations)/steps
                 <<" predictions="<<guesses
                 <<" setup_ms="<<std::chrono::duration<double,std::milli>(begin-setup).count()<<'\n';
        require(balance<1.e-9 && std::isfinite(e/ref),"invalid affine flow balance");
        for(int j:{0,1}) {
            Error v{};
            for(auto& a:samples)if(a.side==(j?1:-1)) {
                v.p+=a.p;v.g+=a.g;v.tau+=a.tau;v.p0+=a.p0;v.g0+=a.g0;v.tau0+=a.tau0;v.area+=a.area;
            }
            auto r=result.error[j];
            r[0]=sqrt(v.p/v.p0);r[1]=sqrt(v.g/v.g0);r[2]=sqrt(v.tau/v.tau0);
            std::cout<<"side="<<j<<" p="<<r[0]<<" dpdn="<<r[1]<<" shear="<<r[2]<<" area="<<v.area<<'\n';
            require(v.area>0. && std::isfinite(r[0]+r[1]+r[2]),"invalid affine wall");
        }
    }
    return result;
}

void directions() {
    constexpr double a=1.3,b=.37,da=.19,db=-.21,dt=2.5e-5;
    auto ad=run<Dual>(8,{{a,da},{b,db}},4,dt);
    for(double h:{1.e-4,2.e-5}) {
        auto x=run<double>(8,{a-h*da,b-h*db},4,dt);
        auto y=run<double>(8,{a+h*da,b+h*db},4,dt);
        require(!ad.wall.empty() && ad.groups==x.groups && ad.groups==y.groups &&
                ad.wall==x.wall && ad.wall==y.wall,"shape signature changed");
        double error[6]{},norm[6]{};
        auto check=[&](int i,Dual v,double l,double r) {
            double fd=(r-l)/(2.*h);
            norm[i]+=fd*fd;error[i]+=std::pow(v.d-fd,2);
        };
        for(std::size_t i=0;i<ad.velocity.size();i++)for(int d=0;d<3;d++)
            check(0,ad.velocity[i][d],x.velocity[i][d],y.velocity[i][d]);
        for(int i:ad.wall) {
            auto v=ad.loads[i];auto l=x.loads[i],r=y.loads[i];
            check(1,v.pressure,l.pressure,r.pressure);
            check(2,v.normalDerivative,l.normalDerivative,r.normalDerivative);
            check(3,v.area,l.area,r.area);
            for(int d=0;d<3;d++) {
                check(4,v.shear[d],l.shear[d],r.shear[d]);
                check(5,v.flux[d],l.flux[d],r.flux[d]);
            }
        }
        std::cout<<"h="<<h<<" arcs="<<ad.wall.size()<<" fd(v,p,dpdn,area,shear,force)=";
        for(int i=0;i<6;i++)std::cout<<" "<<sqrt(error[i]/norm[i]);
        std::cout<<'\n';
        for(int i=0;i<6;i++)require(error[i]<1.e-8*norm[i],"affine shape derivative");
    }
}

void temporal(Swirl<double> data) {
    // Keep the same discrete space, end time and total deformation.
    // Same-space coefficient differences are physical mass norms after F.
    constexpr double span=.0016;
    double a=std::exp(data.k*(.141+span)),b=data.amplitude*std::sin(wave*(.141+span));
    auto distance=[&](const Result<double>& u,const Result<double>& v) {
        double value=0.;
        require(u.velocity.size()==v.velocity.size() && u.groups==v.groups,"changed time test space");
        for(std::size_t j=0;j<u.velocity.size();j++) {
            auto x=u.velocity[j],y=v.velocity[j];
            value+=std::pow(a*(x.x-y.x)+b*(x.y-y.y),2)+std::pow((x.y-y.y)/a,2)+std::pow(x.z-y.z,2);
        }
        return sqrt(value);
    };
    auto previous=run<double>(8,data,8,span/8,true);
    double last=0.;
    for(int count:{16,32,64}) {
        auto current=run<double>(8,data,count,span/count,true);
        double change=distance(current,previous);
        std::cout<<"steps="<<count<<" velocity_difference="<<change;
        if(last>0.) {
            double order=std::log2(last/change);
            std::cout<<" order="<<order;
            require(order>2.7 && order<3.5,"time order on moving coordinates");
        }
        std::cout<<'\n';
        require(std::isfinite(change) && change>0.,"time refinement");
        previous=std::move(current);
        last=change;
    }
    auto cold=run<double>(8,data,64,span/64);
    double d=distance(previous,cold);
    std::cout<<"prediction_delta="<<d<<'\n';
    require(d<1.e-8,"prediction changed converged field");
}
}

int main(int argc,char** argv) {
    std::cout<<std::unitbuf<<std::setprecision(10);
    Swirl<double> data{1.3,.37};
    gpu::DeviceArray<double> check(threads);
    checkPde<<<1,threads>>>(data,check.data());
    double peak=0.;
    for(auto v:check.download()) {
        require(std::isfinite(v),"invalid reference");
        peak=std::max(peak,v);
    }
    std::cout<<"source_fd="<<peak<<'\n';
    require(peak<1.e-7,"manufactured ALE equations");
    if(argc==1)directions();
    else if(std::string_view(argv[1])=="temporal")temporal(data);
    else {
        const bool warm=std::string_view(argv[1])=="warm";
        require(warm || std::string_view(argv[1])=="sweep","use sweep, warm or temporal");
        for(int n:{8,12,16,24}) {
            auto v=run(n,data,16,2.5e-5,warm);
            if(n==24)for(auto& e:v.error)
                require(e[0]<.001 && e[1]<.01 && e[2]<.001,"fine affine wall accuracy");
        }
    }
}
