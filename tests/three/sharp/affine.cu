#include "ring_fixture.cuh"
#include "three/sharp/affine.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>
#include <string_view>
#include <type_traits>

using namespace sharp_test;
using arborflow::Dual;
namespace {
constexpr double inner=.1871,outer=.421,nu=.0012;
__device__ double exponentiate(double x){return exp(x);}
__device__ Dual exponentiate(Dual x){return arborflow::exponential(x);}

// Exact incompressible strain flow. The walls follow the absolute
// velocity w = d' + diag(k,-k,0)(x-c-d), so v vanishes everywhere.
template<class T> struct Stretch {
    int axis;
    T k;
    int bad=0;
    __device__ AffinePose<T> pose(double t) const {
        int x=(axis+1)%3,y=(axis+2)%3;
        AffinePose<T> a{};
        T s=exponentiate(k*t);
        a.F.e[axis][axis]=1.;
        a.F.e[x][x]=s;
        a.F.e[y][y]=1./s;
        a.Fdot.e[x][x]=s*k;
        a.Fdot.e[y][y]=-k/s;
        a.Fddot.e[x][x]=s*k*k;
        a.Fddot.e[y][y]=k*k/s;
        a.acceleration[x]=.21;a.acceleration[y]=-.13;
        a.velocity=a.acceleration*t;
        a.shift=a.acceleration*(.5*t*t);
        if(bad==1)a.F.e[y][y]=2./s;
        if(bad==2)a.Fdot.e[x][x]=0.;
        if(bad==3)a.Fddot.e[y][y]=0.;
        if(bad==4)a.shift[x]=1.;
        return a;
    }
    __device__ Vec<T> velocity(Vec<T> X,double t) const {
        int x=(axis+1)%3,y=(axis+2)%3;
        T s=exponentiate(k*t);
        Vec<T> u{};
        u[x]=.21*t+k*s*(X[x]-.5);
        u[y]=-.13*t-k*(X[y]-.5)/s;
        return u;
    }
    __device__ Vec<T> force(Vec<T>,double) const {return {};}
};

template<class T> struct Error {
    T pressure,slope,area;
    Vec<T> shear,flux;
    long long side; // Keep the downloaded diagnostic free of trailing padding.
};

template<class T>
__global__ void reference(Mesh<T> m,const FaceLoad<T>* loads,Stretch<T> data,double t,
                          T gauge,Error<T>* diff) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.faceCount)return;
    auto& f=m.faces[i];
    auto& e=diff[i];
    e={};
    bool innerWall=f.boundary==Boundary::Lower;
    if(!innerWall && f.boundary!=Boundary::Upper)return;
    e.side=innerWall?-1:1;
    int x=(m.axis+1)%3,y=(m.axis+2)%3;
    T k=data.k,s=exponentiate(k*t);
    T mean=.125*k*k*(s*s+1./(s*s))*(inner*inner+outer*outer);
    T pressure=0.,slope=0.,area=0.;
    Vec<T> shear{},flux{};
    for(int j=0;j<f.tiles*TriangleRule::count;j++) {
        auto q=f.samples[j];
        T X=(q.x[x]-.5)*s,Y=(q.x[y]-.5)/s;
        T p=mean+gauge-.21*X+.13*Y-.5*k*k*(X*X+Y*Y);
        Vec<T> N{},tau{};
        N[x]=q.normal[x]*(double(e.side)/s);
        N[y]=q.normal[y]*(double(e.side)*s);
        T a=root(dot(N,N));
        T weight=q.weight*a;
        area=area+weight;
        tau[x]=-2.*nu*k*N[x];tau[y]=2.*nu*k*N[y];
        shear=shear+(tau-N*(dot(tau,N)/dot(N,N)))*q.weight;
        pressure=pressure+p*weight;
        slope=slope-((.21+k*k*X)*N[x]+(-.13+k*k*Y)*N[y])*q.weight;
        flux=flux+(N*p+tau)*q.weight;
    }
    auto observed=loads[i];
    e.pressure=observed.pressure-pressure/area;
    e.slope=observed.normalDerivative-slope/area;
    e.area=observed.area-area;
    e.shear=observed.shear-shear*(1./area);
    e.flux=observed.flux-flux;
}

template<class T>
void hydro(int axis,T k,double start,int count,bool cache) {
    RingSpace<T> grid(8,axis,.5,.5,{inner,.23,.37,outer},true,2,.35,false,true);
    auto s=grid.s;
    arborflow::three::sharp::Gradient<T> matrix;
    auto op=matrix.build(s,true);
    Stretch<T> data{axis,k};
    AffineRings<T> flow(op,{nu,0.},cache);
    flow.initialize(data,start);
    Loads<T> loads;
    auto m=s.domain.mesh;
    gpu::DeviceArray<Error<T>> diff(m.faceCount);
    double p=0.,slope=0.,shear=0.,force=0.,v=0.,area=0.,balance=0.,tangent=0.;
    auto error=[&](double& max,Dual x) {
        require(std::isfinite(x.v+x.d),"nonfinite affine result");
        max=std::max(max,std::abs(x.v));
        tangent=std::max(tangent,std::abs(x.d));
    };
    for(int i=0;i<=count;i++) {
        if(i)flow.step(data,.0001);
        if(i && i!=count && i%8)continue;
        T gauge=1.37;
        flow.pressure(data,loads,gauge);
        reference<<<blocks(m.faceCount),threads>>>(m,loads.faces(),data,flow.time(),gauge,diff.data());
        gpu::check(cudaGetLastError(),"elliptic surface reference");
        double total[2][3]{};
        auto face=copy(loads.faces(),m.faceCount);
        auto e=diff.download();
        for(int j=0;j<m.faceCount;j++)if(e[j].side) {
            error(p,e[j].pressure);error(slope,e[j].slope);error(area,e[j].area);
            for(int d=0;d<3;d++) {
                error(shear,e[j].shear[d]);error(force,e[j].flux[d]);
                total[e[j].side>0][d]+=Dual(face[j].flux[d]).v;
            }
        }
        for(int j:{0,1}) {
            double a=pi*(j?-outer*outer:inner*inner);
            error(force,total[j][(axis+1)%3]-.21*a);
            error(force,total[j][(axis+2)%3]+.13*a);
        }
        for(auto u:copy(flow.velocity(),s.domain.count*nodes))
            for(int d=0;d<3;d++)error(v,u[d]);
        auto budget=copy(loads.cells(),s.domain.count);
        auto groups=copy(s.domain.groups,s.domain.count);
        for(int j=0;j<s.domain.count;j++)if(!groups[j].wall)
            for(int d=0;d<3;d++) {
                auto& a=budget[j];
                balance=std::max(balance,std::abs(Dual(a.body[d]).v-Dual(a.rate[d]).v-
                                  Dual(a.openFlux[d]).v-Dual(a.wall[d]).v));
            }
    }
    std::cout<<"axis="<<axis<<" k="<<Dual(k).v<<" t="<<flow.time()<<" stretch="<<exp(flow.time()*Dual(k).v)
             <<" cache="<<cache<<" dual="<<std::is_same_v<T,Dual><<" groups="<<s.domain.count
             <<" coeff="<<v<<" p="<<p<<" dpdn="<<slope<<" shear="<<shear<<" force="<<force
             <<" area="<<area<<" balance="<<balance<<" tangent="<<tangent<<'\n';
    require(v<1.e-8 && p<1.e-6 && slope<1.e-4 && shear<1.e-7 && force<1.e-7 &&
            area<1.e-12 && balance<1.e-9 && tangent<1.e-5,"affine strain solution");
    for(int bad:{1,2,3,4}) {
        auto state=flow.velocity();
        double time=flow.time();
        data.bad=bad;
        bool rejected=false;
        try {flow.step(data,.0001);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected && state==flow.velocity() && time==flow.time(),"invalid deformation accepted");
    }
}

// Freeze a sheared configuration. When rate is nonzero the grid
// motion adds -2 F^-1 Fdot v to the reference momentum equation.
struct Shear {
    double rate;
    __device__ AffinePose<double> pose(double t) const {
        AffinePose<double> a{};
        a.F={{{1.27,0.,0.},{.32+rate*t,1./1.27,0.},{0.,0.,1.}}};
        a.Fdot.e[1].x=rate;
        return a;
    }
    __device__ Point force(Point,double) const {return {};}
    __device__ Point velocity(Point X,double) const {return {rate*(X.y-.5),0.,0.};}
};

__global__ void perturb(Space<double> s,Point* u) {
    int i=threadIdx.x,c=blockIdx.x;
    if(i>=nodes)return;
    double w=i<s.mass[c].first()?0.:.03*sqrt(s.domain.groups[c].volume);
    int j=c*nodes+i;
    u[j]=Point{sin(.17*j),cos(.23*j),sin(.39*j)}*w;
}

void budget(double rate,RingBand band) {
    std::vector<double> radii{inner,.23,.37,outer};
    if(band==RingBand::TangentialCubic)radii={inner,.21,.23,.37,.40,outer};
    RingSpace<double> grid(8,2,.5,.5,radii,true,2,.35,false,true,band);
    auto s=grid.s;
    arborflow::three::sharp::Gradient<double> matrix;
    auto op=matrix.build(s,true);
    gpu::DeviceArray<AffineStage<double>> stage(3);
    gpu::DeviceArray<int> status(1);
    status.fillBytes(0);
    Shear motion{rate};
    affine::evaluateStages<double><<<1,32>>>(s.domain.mesh,motion,0.,0.,nullptr,stage.data(),status.data());
    require(status.download()[0]==0,"invalid shear motion");
    affine::Pullback<double,Shear> source{motion,stage.data(),0.,0.};
    Momentum<double> momentum(op);
    Projection<double> projection(op,true,nullptr,&stage.data()->metric);
    int n=nodes*s.domain.count;
    gpu::DeviceArray<Point> u(n),rhs(n);
    perturb<<<s.domain.count,32>>>(s,u.data());
    projection.project(u.data(),nullptr,1.e-12,1.e-13,4096);
    auto v=u.download();
    auto map=[](Point q){return Point{1.27*q.x+.32*q.y,q.y/1.27,q.z};};
    double previous=0.;
    for(auto transport:{Transport<double>{0.,0.},{nu,0.},{nu,.5}}) {
        momentum.residual(u.data(),rhs.data(),source,0.,0.,transport);
        auto r=rhs.download();
        projection.project(rhs.data(),nullptr,1.e-12,1.e-13,4096);
        auto p=rhs.download();
        double upwind=0.,work=0.,pressure=0.,gridWork=0.;
        for(auto f:copy(momentum.exchanges(),s.domain.mesh.faceCount))upwind+=f.upwind;
        for(int j=0;j<n;j++) {
            auto x=map(v[j]),y=map(r[j]),z=map(p[j]);
            for(int d=0;d<3;d++) {
                work+=x[d]*y[d];
                pressure+=x[d]*(z[d]-y[d]);
            }
            gridWork+=2.*x.x*rate*v[j].y;
        }
        double balance=work+gridWork+upwind;
        std::cout<<"cubic="<<(band==RingBand::TangentialCubic)
                 <<" rate="<<rate<<" nu="<<transport.viscosity<<" cw="<<transport.cw
                 <<" raw="<<work<<" geometric="<<gridWork<<" upwind="<<upwind
                 <<" viscous="<<balance<<" pressure="<<pressure<<'\n';
        require(upwind>0. && std::abs(pressure)<1.e-9,"pressure work");
        if(!transport.viscosity)require(std::abs(balance)<1.e-10*upwind,"affine kinetic balance");
        else require(balance<previous,"affine viscous or SGS energy growth");
        previous=balance;
    }
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(10);
    for(int d:{2,1,0})hydro(d,2.4,.15,4,true);
    hydro(2,2.4,.15,4,false);
    hydro<Dual>(2,{2.4,.7},.15,4,true);
    for(auto band:{RingBand::Quadratic,RingBand::TangentialCubic}) {
        budget(0.,band);
        budget(.43,band);
    }
    if(argc>1)hydro(2,40.,0.,100,true);
}
