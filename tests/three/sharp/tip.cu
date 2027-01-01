#include "plate_fixture.cuh"
#include "tip_check.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>

using namespace sharp_test;
namespace {
// Check the two leading angular functions and both radial orders
// without using any DG operators or manufactured flow routines.
__global__ void modes(double* error,int direction) {
    Tip<double> tip{0.,0.,.213,direction};
    int i=threadIdx.x;
    double theta=2.94*sin(.98*i),r=.014+.19*(i+.5)/threads;
    Point p{direction*r*cos(theta),0.,r*sin(theta)};
    constexpr double h=2.e-5;
    TipMode<double> exact[tipCount];
    tip.sample(p,exact);
    double peak=0.;
    for(int j=0;j<tipCount;j++) {
        auto& m=exact[j];
        Point f{};
        double div=0.;
        for(int d=0;d<3;d+=2) {
            Point dx{};dx[d]=h;
            TipMode<double> a[tipCount],b[tipCount],c[tipCount],e[tipCount];
            tip.sample(p+dx,a);tip.sample(p-dx,b);
            tip.sample(p+dx*2.,c);tip.sample(p-dx*2.,e);
            auto du=((a[j].velocity.u-b[j].velocity.u)*8.-(c[j].velocity.u-e[j].velocity.u))*(1./(12.*h));
            auto lap=((a[j].velocity.u+b[j].velocity.u)*16.-m.velocity.u*30.-
                      (c[j].velocity.u+e[j].velocity.u))*(1./(12.*h*h));
            double dp=(8.*(a[j].pressure-b[j].pressure)-c[j].pressure+e[j].pressure)/(12.*h);
            auto grad=du-m.velocity.grad.col[d];
            peak=fmax(peak,sqrt(dot(grad,grad))+fabs(dp-m.pressureGradient[d]));
            div+=du[d];
            f=f-lap;f[d]+=dp;
        }
        auto v=f-m.regular;
        peak=fmax(peak,(sqrt(dot(v,v))+fabs(div))/(1.+sqrt(dot(f,f))));
    }
    error[i]=peak;
}

// Reintegrate the complete field through the public one-sided point
// evaluator. Map the integration variable to sqrt(distance) to avoid
// sampling the singular endpoint, splitting at the support boundary.
template<class T>
__global__ void traces(TipView<T> v,T nu,Vec<T>* out,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto& s=v.op.space;
    auto& m=s.domain.mesh;
    if(i>=m.faceCount)return;
    auto& f=m.faces[i];
    out[i]={};
    if(f.boundary!=Boundary::Lower && f.boundary!=Boundary::Upper)return;
    int c=s.domain.group[f.left<0?f.right:f.left];
    int side=f.boundary==Boundary::Lower?1:-1;
    T a=0.,b=0.,lo=0.,hi=0.;
    for(int k=0;k<f.polygon.count;k++) {
        auto x=s.frame->project(f.polygon.point[k]);
        T r=(v.tip.end-x.x)*double(v.tip.direction);
        if(!k || value(r)<value(a))a=r;
        if(!k || value(r)>value(b))b=r;
        if(!k || value(x.y)<value(lo))lo=x.y;
        if(!k || value(x.y)>value(hi))hi=x.y;
    }
    Vec<T> integral{};
    T lower=value(a)<1.e-13?T(0.):root(a);
    T last=root(b);
    auto radius=root(v.tip.radius);
    for(int panel=0;panel<2;panel++) {
        auto upper=panel?last:radius;
        if(value(upper)>value(last))upper=last;
        if(value(upper)<=value(lower))continue;
        for(int j=0;j<3;j++)for(int k=0;k<8;k++) {
            Gauss8 g(k);
            T rho=lower+(upper-lower)*(j+g.point)/3.;
            T r=rho*rho;
            for(int z=-1;z<=1;z++) {
                T y=lo+(hi-lo)*(.5+z*sqrt(.15));
                auto X=s.frame->world({v.tip.end-v.tip.direction*r,y,v.tip.level});
                Sample<T> u;
                T p;
                Vec<T> dp;
                if(!v.sample(c,X,u,p,dp,true) || !isfinite(value(dot(dp,dp)))) {
                    atomicOr(error,1);return;
                }
                auto& d=u.grad.col;
                T w=(upper-lower)*rho*(2.*g.w/3.)*(z?5./18.:4./9.);
                integral=integral+Vec<T>{p,nu*side*(d[2].x+d[0].z),nu*side*(d[2].y+d[1].z)}*w;
            }
        }
        lower=upper;
    }
    out[i]=integral*(1./(b-a));
}

// With a zero enrichment amplitude, both integration paths must give
// the same weak polynomial operator. Use a continuous velocity with
// zero wall trace, so numerical upwinding introduces no sign kink.
struct Polynomial {
    double level;
    __device__ Point velocity(Point x,double) const {
        double d=x.z-level;
        return {d*(1.+.17*x.x),.3*d*d,-.2*d*d};
    }
    __device__ Point force(Point x,double) const {
        return {x.x*x.y*x.y,x.y*x.z,x.z*x.z*x.x};
    }
};

void compareIntegration(int axis) {
    PlateGrid<double> grid(5,axis,.371,.0137,.467,1,.029);
    Aggregates<double> groups;
    auto part=groups.build(grid.tree.deviceView(),grid.layers,grid.fluid,.2);
    ModalSpace<double> basis;
    auto space=basis.build(part,grid.layers,grid.plate.tangent,0,true);
    arborflow::three::sharp::Gradient<double> gradient;
    auto op=gradient.build(space,true);
    Momentum<double> fan(op,false),prism(op);
    int n=nodes*part.count,faces=part.mesh.faceCount;
    gpu::DeviceArray<Point> state(n),base(n),fast(n);
    gpu::DeviceArray<TipVector<double>> alpha(1),moments(3*faces);
    alpha.fillBytes(0);
    Polynomial profile{grid.level};
    Tip<double> tip{grid.plate.end,grid.level,.18,1};
    edge::Lift<double,Polynomial> input{profile,tip,.002,alpha.data(),moments.data()};
    fan.initialize(state.data(),profile,0.);
    prism.initialize(fast.data(),input,0.);
    auto difference=[](const auto& a,const auto& b) {
        double delta=0.,scale=0.;
        for(std::size_t i=0;i<a.size();i++)for(int j=0;j<3;j++) {
            delta+=std::pow(a[i][j]-b[i][j],2);
            scale+=std::pow(a[i][j],2);
        }
        return std::sqrt(delta/scale);
    };
    double mass=difference(state.download(),fast.download());
    fan.residual(state.data(),base.data(),profile,0.,0.,{.002,0.});
    prism.residual(state.data(),fast.data(),input,0.,0.,{.002,0.});
    double residual=difference(base.download(),fast.download());
    auto x=copy(fan.exchanges(),faces),y=copy(prism.exchanges(),faces);
    double flux=0.;
    for(int i=0;i<faces;i++) {
        flux=std::max(flux,std::abs(x[i].mass-y[i].mass));
        for(int j=0;j<3;j++)flux=std::max(flux,std::abs(x[i].momentum[j]-y[i].momentum[j]));
    }
    std::cout<<"span="<<axis<<" mass="<<mass<<" residual="<<residual<<" flux="<<flux<<'\n';
    require(mass<1.e-10 && residual<1.e-9 && flux<1.e-11,"prismatic volume or common flux");
}

// Independent polar integral for a compact, unforced initial field.
// Integrate the half-integer Fourier harmonics analytically. No slip and
// solenoidality give integral |grad u|^2 = integral |curl u|^2 here.
struct Decay {
    Tip<double> tip;
    TipVector<double> a;
    __device__ Point velocity(Point p,double) const {
        TipMode<double> m[tipCount];
        Point u{};
        if(tip.sample(p,m))for(int j=0;j<tipCount;j++)u=u+m[j].velocity.u*a[j];
        return u;
    }
    __device__ Point force(Point,double) const {return {};}
};

__global__ void reference(Decay data,Point* out) {
    int i=threadIdx.x;
    Gauss8 g(i%8);
    double R=data.tip.radius,t=(i/8+g.point)/4.,r=t*R,q=t*t;
    Point sum{};
    for(int j=0;j<2;j++) {
        double h=0.,A=0.,B=0.;
        constexpr int coeff[5]{1,-4,6,-4,1};
        for(int k=0;k<6;k++) {
            double b=(k<5?coeff[k]*data.a[j]:0.)+(k?coeff[k-1]*data.a[j+2]:0.);
            for(int l=0;l<k;l++)b*=q;
            h+=b;A+=(2*k+1.5)*b;B+=2*k*(2*k+3)*b;
        }
        double low=(j?1.:3.)*(B+2.*h);
        sum.x+=.5*r*r*((j?2.5:4.5)*h*h+(j?2.:10.)*A*A);
        sum.y+=B*B+low*low;
    }
    sum=sum*(pi*R*g.w/4.);
    for(int j=16;j;j/=2) {
        sum.x+=__shfl_down_sync(0xffffffffu,sum.x,j);
        sum.y+=__shfl_down_sync(0xffffffffu,sum.y,j);
    }
    if(!i)*out=sum;
}

void decay() {
    PlateGrid<double> grid(10,2,.371,.0137,.467,1,.029);
    auto tree=grid.tree.deviceView();
    Aggregates<double> ag;
    auto part=ag.build(tree,grid.layers,grid.fluid,.2);
    ModalSpace<double> modal;
    auto s=modal.build(part,grid.layers,grid.plate.tangent,0,true);
    arborflow::three::sharp::Gradient<double> grad;
    Decay data{{grid.plate.end,grid.level,.213,1},{{.023,-.019,.015,.010}}};
    constexpr double nu=.002,dt=1.e-6;
    TipAdvance<double> flow(grad.build(s,true),tree.grid,data.tip,nu);
    gpu::DeviceArray<Point> ref(1);
    reference<<<1,32>>>(data,ref.data());
    auto expected=ref.download()[0];
    flow.initialize(data);
    double start=copy(flow.energy(),1)[0],last=start;
    for(int i=0;i<4;i++) {
        flow.step(data,dt);
        double next=copy(flow.energy(),1)[0];
        double loss=(last-next)/dt;
        std::cout<<"step="<<i+1<<" energy="<<last<<" loss="<<loss<<" rel_E0="<<start/expected.x-1.
                 <<" rel_loss0="<<loss/(nu*expected.y)-1.<<'\n';
        require(next>0. && last>next,"unforced kinetic energy");
        if(!i)require(std::abs(start/expected.x-1.)<1.e-3 && std::abs(loss/(nu*expected.y)-1.)<.01,
                      "initial slit energy or dissipation");
        last=next;
    }
}

// A smooth body force independent of the enrichment functions.
// The additional unknowns must be generated by the time integrator.
template<class T> struct Pulse {
    T centre,level;
    __device__ Vec<T> velocity(Vec<T>,double) const {return {};}
    __device__ Vec<T> rate(Vec<T>,double) const {return {};}
    __device__ Vec<T> force(Vec<T> p,double t) const {
        T x=p.x-centre,z=p.z-level;
        return {(.7+.31*t)*z+.13*radial::sine(2.*pi*p.y),
                .23*x*z,(1.+.51*t)*(x+.3*x*x)};
    }
};

template<class T> struct Result {
    std::vector<Vec<T>> u,loads;
    TipVector<T> a,p;
    std::vector<int> groups,wall;
};

template<class T>
Result<T> run(int direction,double h,int axis=2) {
    PlateGrid<T> grid(5,axis,.371,.0137,.467,1,.029,h);
    auto m=grid.fluid;
    auto tree=grid.tree.deviceView();
    require(!m.contact,"tip derivative needs a smooth cut");
    Aggregates<T> ag;
    auto part=ag.build(tree,grid.layers,m,.2);
    ModalSpace<T> modal;
    auto s=modal.build(part,grid.layers,grid.plate.tangent,0,true);
    arborflow::three::sharp::Gradient<T> grad;
    auto op=grad.build(s,true);
    Tip<T> tip{direction>0?grid.plate.end:grid.plate.begin,grid.level,seed<T>(.18-.013*h,-.013),direction};
    T viscosity=seed<T>(.002+.0003*h,.0003);
    TipAdvance<T> flow(op,tree.grid,tip,viscosity);
    Pulse<T> pulse{grid.centre,grid.level};
    flow.initialize(pulse);
    for(int i=0;i<4;i++)flow.step(pulse,1.e-5);
    Result<T> out;
    out.u=copy(flow.regular(),part.count*nodes);
    out.loads=copy(flow.wall(pulse),m.faceCount);
    out.groups=copy(part.group,m.count);
    auto faces=copy(m.faces,m.faceCount);
    for(int i=0;i<m.faceCount;i++)
        if(faces[i].boundary==Boundary::Upper || faces[i].boundary==Boundary::Lower)out.wall.push_back(i);
    gpu::DeviceArray<Vec<T>> check(m.faceCount);
    gpu::DeviceArray<int> invalid(1);invalid.fillBytes(0);
    traces<<<blocks(m.faceCount),threads>>>(flow.view(),viscosity,check.data(),invalid.data());
    auto integrated=check.download();
    require(!invalid.download()[0],"invalid point trace");
    double wallError=0.,dWallError=0.;
    for(int i:out.wall)for(int j=0;j<3;j++) {
        Dual a=out.loads[i][j],b=integrated[i][j];
        require(std::isfinite(b.v+b.d),"nonfinite integrated point trace");
        wallError=std::max(wallError,std::abs(a.v-b.v));
        dWallError=std::max(dWallError,std::abs(a.d-b.d));
    }
    out.a=copy(flow.strength(),1).front();
    out.p=copy(flow.pressureStrength(),1).front();
    auto error=constraints(flow.view(),out.u);
    double peak=0.;
    for(int k=0;k<tipCount;k++)peak=std::max(peak,std::abs(Dual(out.a[k]).v));
    std::cout<<"axis="<<axis<<" end="<<direction<<" h="<<h<<" strength="<<peak<<" div="<<error.div
             <<" tangent="<<error.linear<<" pressure_work="<<error.work
             <<" trace="<<wallError<<" dtrace="<<dWallError<<'\n';
    require(error.div<1.e-9 && error.linear<1.e-8 && error.work<1.e-11 && peak>1.e-10,"augmented divergence or forcing");
    require(wallError<1.e-9 && dWallError<1.e-8,"inconsistent one-sided tractions");
    bool rejected=false;
    auto bad=tip;
    bad.radius=1.;
    try {TipAdvance<T> attempt(op,tree.grid,bad,viscosity);}
    catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"tip support outside the domain");
    return out;
}
}

int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    for(int axis=0;axis<3;axis++)compareIntegration(axis);
    decay();
    for(int axis:{0,1}) {
        run<double>(1,0.,axis);
        run<Dual>(-1,0.,axis);
    }
    for(int direction:{1,-1}) {
        gpu::DeviceArray<double> errors(threads);
        modes<<<1,threads>>>(errors.data(),direction);
        double peak=0.;
        for(double e:errors.download()) {
            require(std::isfinite(e),"invalid eigenmode");
            peak=std::max(peak,e);
        }
        std::cout<<"mode_fd="<<peak<<'\n';
        require(peak<1.e-5,"Stokes eigenmodes");
        auto ad=run<Dual>(direction,0.);
        for(double h:{1.e-4,2.e-5}) {
            auto left=run<double>(direction,-h),right=run<double>(direction,h);
            require(ad.groups==left.groups && ad.groups==right.groups && ad.wall==left.wall && ad.wall==right.wall,
                    "topology changed across difference");
            double diff[5]{},norm[5]{};
            auto check=[&](int k,Dual u,double a,double b) {
                double fd=(b-a)/(2.*h);
                diff[k]+=std::pow(fd-u.d,2);norm[k]+=fd*fd;
            };
            for(std::size_t i=0;i<ad.u.size();i++)for(int j=0;j<3;j++)
                check(0,ad.u[i][j],left.u[i][j],right.u[i][j]);
            for(int j=0;j<tipCount;j++) {
                check(1,ad.a[j],left.a[j],right.a[j]);
                check(2,ad.p[j],left.p[j],right.p[j]);
            }
            for(int i:ad.wall)for(int j=0;j<3;j++)
                check(j?4:3,ad.loads[i][j],left.loads[i][j],right.loads[i][j]);
            std::cout<<"h="<<h<<" fd(regular,alpha,beta,p,tau)=";
            for(int i=0;i<5;i++)std::cout<<" "<<sqrt(diff[i]/norm[i]);
            std::cout<<'\n';
            for(int i=0;i<5;i++)require(diff[i]<1.e-8*norm[i],"differentiated slit advance");
        }
    }
}
