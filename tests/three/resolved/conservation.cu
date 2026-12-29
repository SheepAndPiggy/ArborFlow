#include "three/resolved/solver.cuh"
#include "three/les.cuh"
#include "check.hpp"
#include <algorithm>
#include <array>
#include <iomanip>
#include <random>
#include <vector>
using namespace arborflow::three;
using namespace arborflow::three::resolved;
namespace {
template<class T> std::vector<T> read(const T* p,int n) {
    std::vector<T> x(n);
    gpu::check(cudaMemcpy(x.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost),"test download");
    return x;
}
double square(Point x) {return x.x*x.x+x.y*x.y+x.z*x.z;}
Point column(Symmetric<double> a,int j) {
    if(j==0) return {a.xx,a.xy,a.xz};
    if(j==1) return {a.xy,a.yy,a.yz};
    return {a.xz,a.yz,a.zz};
}
int id(int c,int f,int t) {return c*nodes+node(f/2,2*(f%2),t%3,t/3);}
double w(int t) {return weight(t%3)*weight(t/3);}
struct Integral {long double x[3]{};};

// Independent Butcher form. Project the derivatives, whereas Solver
// projects the stage states. Integrate physical wall gradients directly,
// then account for the equations eliminated by strong Dirichlet data.
void checkStep(Layout l,double nu,double cw,const Point* initial) {
    constexpr double dt=1.e-5;
    Point drive{1.,.5,-.25};
    Solver<double> solver(l,{nu,cw,drive,dt});
    solver.initialize(initial);
    auto m=solver.mesh();
    int n=nodes*l.count();
    auto layers=read(m.layers,l.layers());
    auto base=read(solver.velocity(),n),state=base,result=base;
    Projection<double> projection(m);
    Momentum<double> momentum(m);
    gpu::DeviceArray<Point> u(n),flux(n),rate(n);
    Integral wall,eliminated;
    long double pressure=0;
    for(int j=0;j<3;j++) {
        double b=j==2 ? 2./3 : 1./6;
        u.upload(state);
        reconstructFlux(m.links,u.data(),flux.data());
        momentum.evaluate(u.data(),flux.data(),nu,cw,rate.data());
        auto k=rate.download();
        for(int i=0;i<n;i++) {
            auto cell=layers[m.layerIndex(i/nodes)];
            int t=i%nodes;
            for(int a=0;a<3;a++) {
                k[i][a]+=drive[a];
                if(!cell.fixed(t))continue;
                double dy=0;
                for(int p=0;p<3;p++)
                    dy+=deriv(1+cell.wall,p)*state[i+3*(p-1-cell.wall)][a]*cell.inv.y;
                double area=cell.h.x*cell.h.z*weight(t%3)*weight(t/9);
                wall.x[a]+=b*area*cell.wall*nu*(a==1?2.:1.)*dy;
                eliminated.x[a]+=b*cell.volume*mass(t)*k[i][a];
                k[i][a]=0;
            }
        }
        rate.upload(k);
        projection.apply(rate.data());
        auto q=read(projection.impulse(),l.count());
        for(int c=0;c<l.count();c++) {
            auto cell=layers[m.layerIndex(c)];
            if(!cell.wall)continue;
            // Integrated pressure gradient excluding the plate node.
            // The omitted normal derivative has weight h_y/6.
            pressure+=b*cell.h.x*cell.h.z*(cell.wall*q[c].v[0]+(2.*rt3/3)*q[c].v[2]);
        }
        k=rate.download();
        for(int i=0;i<n;i++)for(int a=0;a<3;a++) {
            result[i][a]+=b*dt*k[i][a];
            if(!j)state[i][a]+=dt*k[i][a];
            if(j==1)state[i][a]=base[i][a]+.25*(state[i][a]-base[i][a]+dt*k[i][a]);
        }
    }
    gpu::DeviceArray<Point> impulse(l.wallNodes());
    std::span<Point> output{impulse.data(),impulse.size()};
    bool rejected=false;
    try {solver.advance(1,output.first(output.size()-1));}
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected && solver.step()==0,"wrong wall span accepted");
    solver.advance(1,output);
    auto actual=read(solver.velocity(),n);
    Integral change;
    double stateDefect=0;
    for(int i=0;i<n;i++)for(int a=0;a<3;a++) {
        double w=layers[m.layerIndex(i/nodes)].volume*mass(i%nodes);
        change.x[a]+=w*(actual[i][a]-base[i][a])/dt;
        auto d=std::abs(actual[i][a]-result[i][a]);
        require(d<1.e-11,"projected derivative RK step disagrees with projected states");
        stateDefect=std::max(stateDefect,d);
    }
    auto traction=impulse.download();
    Integral applied;
    for(int i=0;i<l.wallNodes();i++) {
        double area=w(i%9)*layers[0].h.x*layers[0].h.z;
        for(int a=0;a<3;a++)applied.x[a]+=area*traction[i][a]/dt;
        // Check both periodic seams without reading the mesh face table.
        int nx=2*l.nx,nz=2*l.nz,x=i/9%nx,z=i/(9*nx)%nz;
        if(i%3==2) {
            int other=i-2+9*(x+1==nx ? 1-nx : 1);
            closeTo(traction[i].x,traction[other].x,0.,"wall reaction x trace");
        }
        if(i/3%3==2) {
            int other=i-6+9*nx*(z+1==nz ? 1-nz : 1);
            closeTo(traction[i].z,traction[other].z,0.,"wall reaction z trace");
        }
    }
    double defect=0,raw=0,balance=0;
    for(int a=0;a<3;a++) {
        auto d=change.x[a]-2*l.lx*l.lz*drive[a]-wall.x[a]+(a==1?pressure:0.);
        raw=std::max(raw,double(fabsl(d)));
        closeTo(double(d+eliminated.x[a]),0.,1.e-9,"RK momentum balance");
        closeTo(double(change.x[a]+applied.x[a]),2*l.lx*l.lz*drive[a],1.e-9,"wall reaction");
        balance=std::max(balance,double(fabsl(change.x[a]+applied.x[a]-2*l.lx*l.lz*drive[a])));
        defect=std::max(defect,double(fabsl(d+eliminated.x[a])));
    }
    std::cout<<"elements="<<l.count()<<" rk_state="<<stateDefect<<" rk_momentum="<<defect
             <<" without_reaction="<<raw<<" pressure_y="<<double(pressure)<<" load_balance="<<balance<<'\n';
    require(raw>1.e-4 && fabsl(pressure)>1.e-4,"inactive wall budget test");
    solver.advance(2,output);
    auto rest=impulse.download();
    auto reference=read(solver.velocity(),n);
    solver.initialize(initial);
    solver.advance(3,output);
    auto total=impulse.download();
    for(int i=0;i<l.wallNodes();i++)for(int a=0;a<3;a++)
        closeTo(total[i][a],traction[i][a]+rest[i][a],1.e-13,"impulse not additive");
    solver.advance(0,output);
    for(auto x:impulse.download())closeTo(square(x),0.,0.,"zero-step impulse");
    solver.initialize(initial);
    solver.advance(3);
    auto plain=read(solver.velocity(),n);
    for(int i=0;i<n;i++)for(int a=0;a<3;a++)
        closeTo(plain[i][a],reference[i][a],0.,"reaction altered the velocity");
}

// Sum the two volume balances separately. The reference exchange uses
// only traces on physical areas, never the GPU-computed mortar lifts.
void check(Layout l,double nu,double cw) {
    ChannelGrid mesh(l);
    auto m=mesh.view();
    int n=l.count(),N=nodes*n;
    auto faces=read(m.links.faces,n*6);
    auto layers=read(m.layers,l.layers());
    auto layer=[&](int i){return layers[m.layerIndex(i)];};
    std::vector<Point> field(N);
    std::mt19937 rng(421);
    std::uniform_real_distribution<double> r(-1,1);
    for(int k=0;k<N;k++)if(!layer(k/nodes).fixed(k%nodes))field[k]={r(rng),r(rng),r(rng)};
    gpu::DeviceArray<Point> u,flow(N),rate(N);
    u.upload(field);
    Projection<double> pressure(m);
    pressure.apply(u.data());
    reconstructFlux(m.links,u.data(),flow.data());
    auto reference=flow.download();
    projectedTransport(m,u.data(),flow.data());
    Momentum<double> momentum(m);
    momentum.evaluate(u.data(),flow.data(),nu,cw,rate.data());
    field=u.download();
    auto v=flow.download(),y=rate.download();
    double transportError=0;
    for(int k=0;k<N;k++)for(int j=0;j<3;j++) {
        double diff=std::abs(reference[k][j]-v[k][j]);
        require(diff<1.e-12,"transport differs from independent face reconstruction");
        transportError=std::max(transportError,diff);
    }
    auto s=read(momentum.stress(),N);
    Integral core,band,wall,exchange;
    long double energy=0,viscous=0,sgs=0,divLoss=0,jumps=0;
    double maxMass=0,maxMoment=0;
    for(int c=0;c<n;c++) {
        auto cell=layer(c);
        auto& part=c<l.split() ? band : core;
        for(int j=0;j<nodes;j++) {
            int k=c*nodes+j;
            double a=cell.volume*mass(j),div=0;
            for(int d=0;d<3;d++) {
                part.x[d]+=a*y[k][d];
                energy+=a*field[k][d]*y[k][d];
                int i=coordinate(j,d);
                for(int p=0;p<3;p++)div+=deriv(i,p)*field[k+(p-i)*stride(d)][d]*cell.inv[d];
            }
            viscous+=2*nu*s[k].strain2*a;
            sgs+=2*s[k].eddy*s[k].strain2*a;
            divLoss+=div*s[k].gradDiv*a;
        }
        for(int f=0;f<6;f++) {
            auto face=faces[6*c+f];
            int axis=f/2,sign=(f%2)*2-1;
            double area=cell.volume*cell.inv[axis];
            if(face.piece==plate) {
                for(int t=0;t<9;t++) {
                    int k=id(c,f,t);
                    auto stress=column(s[k].tau,axis);
                    closeTo(square(field[k]),0.,0.,"no slip");
                    closeTo(v[k][axis],0.,0.,"wall penetration");
                    for(int a=0;a<3;a++) wall.x[a]+=sign*area*w(t)*stress[a];
                }
                continue;
            }
            if(face.piece>=0 && face.piece<4)continue;
            if(face.piece<0 && sign<0)continue;
            bool split=face.piece==4;
            double massDifference=0;
            double moment[4]{};
            auto measure=[&](double x,double y,double u) {
                moment[0]+=u;
                moment[1]+=u*x;
                moment[2]+=u*y;
                moment[3]+=u*x*y;
            };
            for(int t=0;t<9 && split;t++) {
                int k=id(c,f,t);
                auto stress=column(s[k].tau,axis);
                massDifference+=area*w(t)*v[k][axis];
                measure(t%3-1.,t/3-1.,w(t)*field[k][axis]);
                for(int a=0;a<3;a++)
                    exchange.x[a]+=.5*sign*area*w(t)*(stress[a]-field[k][a]*v[k][axis]);
            }
            for(int q=0;q<face.count();q++) for(int t=0;t<9;t++) {
                int j=face.neighbor[q],k=id(j,f^1,t);
                double scale=6*std::max(layer(j).inv[axis],cell.inv[axis]);
                Point trace{};
                double eddy=0;
                for(int b=0;b<9;b++) {
                    double p=split ? basis(b%3,.5*(q%2)+.25*(t%3))*basis(b/3,.5*(q/2)+.25*(t/3)) : double(t==b);
                    int other=id(c,f,b);
                    for(int a=0;a<3;a++)trace[a]+=p*field[other][a];
                    eddy+=(split?w(b):p)*s[other].eddy;
                }
                auto stress=column(s[k].tau,axis);
                double normal=stabilization*sqrt(.5*(square(trace)+square(field[k]))+1.e-24);
                double damping=.5*sqrt(v[k][axis]*v[k][axis]+1.e-28)+scale*(nu+.5*(eddy+s[k].eddy));
                double a=area*w(t)/face.count();
                if(split) {
                    massDifference-=a*v[k][axis];
                    measure((q%2)+.5*(t%3)-1.,(q/2)+.5*(t/3)-1.,-.25*w(t)*field[k][axis]);
                } else closeTo(trace[axis],field[k][axis],1.e-12,"conforming normal trace");
                for(int d=0;d<3;d++) {
                    double jump=trace[d]-field[k][d];
                    double drag=(damping+(d==axis?normal:0.))*jump;
                    jumps+=a*drag*jump;
                    if(split)exchange.x[d]+=a*(.5*sign*(stress[d]-field[k][d]*v[k][axis])-drag);
                }
            }
            for(double x:moment)maxMoment=std::max(maxMoment,std::abs(x));
            maxMass=std::max(maxMass,std::abs(massDifference));
        }
    }
    double defect=0;
    for(int d=0;d<3;d++) {
        defect=std::max(defect,double(fabsl(core.x[d]-exchange.x[d])));
        defect=std::max(defect,double(fabsl(band.x[d]+exchange.x[d]-wall.x[d])));
    }
    double budget=double(energy+viscous+sgs+divLoss+jumps)/(1.+std::abs(energy));
    std::cout<<"elements="<<n<<" cw="<<cw<<" transport="<<transportError<<" mass="<<maxMass<<" moment="<<maxMoment<<" momentum="<<defect
             <<" work="<<double(energy)<<" molecular="<<double(viscous)<<" sgs="<<double(sgs)
             <<" div_loss="<<double(divLoss)<<" faces="<<double(jumps)<<" budget="<<budget<<'\n';
    require(energy<0 && (cw==0?sgs==0:sgs>0),"wrong dissipation");
    require(maxMoment<1.e-12 && maxMass<1.e-12 && defect<1.e-10 && std::abs(budget)<1.e-11,"nonconservative coupling");
    checkStep(l,nu,cw,u.data());
}

void benchmark(Layout l) {
    Solver<double> flow(l,{1./182.088,.5,{1.,0.,0.},.000125});
    gpu::DeviceArray<Point> seed,wall(l.wallNodes());
    std::span<Point> output{wall.data(),wall.size()};
    std::mt19937 generator(997);
    std::uniform_real_distribution<double> rnd(-1.,1.);
    std::vector<Point> input(l.count()*nodes);
    for(auto& p:input)p={rnd(generator),rnd(generator),rnd(generator)};
    seed.upload(input);
    cudaEvent_t a,b;
    gpu::check(cudaEventCreate(&a),"start");
    gpu::check(cudaEventCreate(&b),"finish");
    constexpr int steps=32;
    auto time=[&](bool loads) {
        flow.initialize(seed.data());
        gpu::check(cudaEventRecord(a),"start step");
        flow.advance(steps,loads ? output : std::span<Point>{});
        gpu::check(cudaEventRecord(b),"end step");
        gpu::check(cudaEventSynchronize(b),"wait for step");
        float ms;
        gpu::check(cudaEventElapsedTime(&ms,a,b),"time step");
        return ms/steps;
    };
    time(false);
    time(true);
    for(int i=0;i<8;i++) {
        std::array<float,2> ms;
        for(int j=0;j<2;j++) {
            int on=(i+j)%2;
            ms[on]=time(on);
        }
        std::cout<<"elements="<<l.count()<<" steps="<<steps<<" trial="<<i
                 <<" plain_ms="<<ms[0]<<" impulse_ms="<<ms[1]<<'\n';
    }
    for(auto p:wall.download())require(std::isfinite(square(p)),"nonfinite benchmark impulse");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
}
}
int main(int argc,char**) {
    std::cout<<std::setprecision(11)<<std::unitbuf;
    check({4,5,2,1,2,1.},.003,0.);
    check({6,4,4,2,3,1.25},.005,.5);
    if(argc>1) {
        benchmark({12,10,5,3,2,1.18});
        benchmark({20,16,5,3,2,1.18});
        benchmark({32,24,5,3,2,1.18});
    }
}
