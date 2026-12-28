#include "three/forest.cuh"
#include "three/report.cuh"
#include "three/momentum.cuh"
#include "three/projection.cuh"
#include "three/mortar.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>
#include <random>
using namespace arborflow::three;
namespace {
__global__ void probes(arborflow::Dual* out) {
    using D=arborflow::Dual;
    for(int i=0;i<5;i++) {
        Gradient<D> g{};
        if(i==1) g.col[1].x=2;
        if(i==2) {
            g.col[0].x={1,1};
            g.col[1].y={-1,-1};
        }
        if(i>=3) {
            double y=i==3 ? 1e-4 : 5e-5;
            g.col[0].x=y;
            g.col[1]={1,-2*y,1};
            g.col[2].z=y;
        }
        out[i]=wale(g,strain(g).square(),1.,0.5);
    }
}

// Independent scalar reference, written as an increment over |m|.
double smoothSpeed(double m,double speed) {
    double w=.005*speed;
    double a=std::abs(m);
    if(a>=w) return a;
    double r=a/w;
    return a+w*std::pow(1-r,3)*(3+r)/8;
}
__global__ void speeds(arborflow::Dual* out) {
    int i=threadIdx.x;
    double m=i ? .005*(i-17)/8. : -6.22981627e-6;
    out[i]=upwindSpeed(arborflow::Dual(m,-2.60692686),arborflow::Dual(.25,.1),true);
}
void reversal() {
    gpu::DeviceArray<arborflow::Dual> data(34);
    speeds<<<1,34>>>(data.data());
    auto a=data.download();
    for(int i=0;i<34;i++) {
        double m=i ? .005*(i-17)/8. : -6.22981627e-6;
        closeTo(a[i].v,smoothSpeed(m,1.),1.e-16,"upwind continuation");
        require(a[i].v>=std::abs(m) && a[i].v<=std::abs(m)+.001875,"upwind dissipation bound");
        double h=i ? 1.e-8 : 1.e-5;
        auto f=[&](double x) {return smoothSpeed(m-2.60692686*x,1.+.4*x);};
        closeTo(a[i].d,(f(h)-f(-h))/(2*h),i ? 1.e-8 : 1.e-6,"speed tangent");
    }
}
void model() {
    gpu::DeviceArray<arborflow::Dual> values(5);
    probes<<<1,1>>>(values.data());
    auto v=values.download();
    closeTo(v[0].v,0,0,"WALE stagnant");
    closeTo(v[1].v,0,0,"WALE shear");
    double expected=std::pow(2./3,1.5)/(std::pow(2.,2.5)+std::pow(2./3,1.25))/36;
    closeTo(v[2].v,expected,1e-15,"WALE strain");
    closeTo(v[2].d,expected,1e-15,"WALE strain derivative");
    double order=log2(v[3].v/v[4].v);
    std::cout<<"WALE strain="<<v[2].v<<" wall_order="<<order<<'\n';
    closeTo(order,3,1e-5,"WALE wall order");
}

double square(Point x) { return x.x*x.x+x.y*x.y+x.z*x.z; }
template<class T> std::vector<T> fetch(const T* p,int n) {
    std::vector<T> data(n);
    gpu::check(cudaMemcpy(data.data(),p,sizeof(T)*n,cudaMemcpyDeviceToHost),"audit output");
    return data;
}
struct FaceIntegrals { double power=0,jump=0,mean=0; };

// Compare the optimized volume terms to the original split product
// and explicit mass-adjoint gradient. Use the same numerical face flux,
// which is checked separately by faceReference below.
__global__ void directForm(Grid g,const Tangent* u,const Tangent* flow,
                           const Stress<arborflow::Dual>* s,const Tangent* lifts,
                           arborflow::Dual nu,Tangent* out,arborflow::Dual* penalty) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    int c=k/nodes,l=k%nodes;
    double h=g.cells[c].h;
    Tangent sum{};
    arborflow::Dual div=0;
    for(int a=0;a<3;a++) {
        int i=coordinate(l,a);
        auto m=flow[k][a];
        for(int j=0;j<3;j++) {
            int p=k+(j-i)*stride(a);
            auto v=flow[p][a];
            div=div+u[p][a]*deriv(i,j);
            auto adv=(u[p]*(m+v)+u[k]*v)*.5;
            sum=sum+(s[p].tau.column(a)-adv)*deriv(i,j);
            sum[a]=sum[a]-s[p].gradDiv*(weight(j)*deriv(j,i)/weight(i));
        }
        if(i==1) continue;
        int f=2*a+i/2,t=faceIndex(l,a);
        auto face=g.face(c,f);
        Tangent sat{};
        if(face.piece==-1) {
            int p=faceNode(face.neighbor[0],f^1,t);
            auto jump=u[k]-u[p];
            auto tau=s[p].tau.column(a)-s[k].tau.column(a);
            auto mu=(nu+.5*(s[k].eddy+s[p].eddy))*(6/h);
            sat=(tau+jump*m)*(.5*(i-1))-jump*(.5*safeSqrt(m*m+1e-28)+mu);
            sat[a]=sat[a]-jump[a]*normalPenalty(u[k],u[p]);
        } else sat=lifts[liftId(face,t)];
        sum=sum+sat*(1./weight(i));
    }
    penalty[k]=div*safeSqrt(dot(u[k],u[k])+1e-24)*(stabilization/3);
    out[k]=sum*(1./h);
}

void compareForms(Grid g,const std::vector<Point>& v) {
    using arborflow::Dual;
    int n=g.count*nodes;
    std::vector<Tangent> values(n),advecting(n);
    // Intentionally include non-solenoidal mass fluxes. Dropping the
    // divergence term in the split form must fail this test.
    for(int i=0;i<n;i++) for(int j=0;j<3;j++) {
        values[i][j]={v[i][j],v[n-1-i][j]};
        advecting[i][j]={v[(i+347)%n][j],v[(i+5)%n][j]};
    }
    gpu::DeviceArray<Tangent> u,m,rate(n),expected(n),lifts(mortarSize*g.mortarCount);
    gpu::DeviceArray<Dual> penalty(n);
    u.upload(values);
    m.upload(advecting);
    Momentum<Dual> op;
    Dual nu(.002,.003);
    op.evaluate(g,u.data(),m.data(),nullptr,nu,Dual(.5,.2),rate.data());
    mortarJumps(g,u.data(),lifts.data());
    mortarRates(g,u.data(),m.data(),op.stress(),nu,lifts.data());
    directForm<<<blocks(n),threads>>>(g,u.data(),m.data(),op.stress(),lifts.data(),nu,expected.data(),penalty.data());
    auto actual=rate.download(),ref=expected.download();
    auto s=fetch(op.stress(),n);
    auto grad=penalty.download();
    double worst=0;
    auto compare=[&](int node,int component,Dual a,Dual b){
        double err=std::max(std::abs(a.v-b.v)/(1+std::abs(b.v)),std::abs(a.d-b.d)/(1+std::abs(b.d)));
        if(!(err<1.e-11)) {
            std::cerr<<std::setprecision(17)<<"node="<<node<<" component="<<component
                     <<" actual=("<<a.v<<","<<a.d<<") expected=("<<b.v<<","<<b.d<<") err="<<err<<'\n';
            throw std::runtime_error("direct and factored momentum or tangent");
        }
        worst=std::max(worst,err);
    };
    for(int i=0;i<n;i++) {
        compare(i,3,s[i].gradDiv,grad[i]);
        for(int j=0;j<3;j++) compare(i,j,actual[i][j],ref[i][j]);
    }
    std::cout<<"direct_form_error="<<worst<<'\n';
}

// Check a full residual whose common transport trace crosses zero.
// Both the advecting field and the speed used for smoothing vary.
void rateDerivative(Grid g,const std::vector<Point>& v) {
    using arborflow::Dual;
    int n=g.count*nodes;
    std::vector<Tangent> velocity(n),flux(n);
    for(int k=0;k<n;k++) for(int a=0;a<3;a++) {
        velocity[k][a]={v[k][a],v[n-1-k][a]};
        flux[k][a]={1.e-8*v[k][a],v[(k+131)%n][a]};
    }
    gpu::DeviceArray<Tangent> u,m,y(n);
    u.upload(velocity);m.upload(flux);
    Momentum<Dual> op;
    op.evaluate(g,u.data(),m.data(),nullptr,.001,.5,y.data(),true);
    auto ad=y.download();
    auto step=[&](double h) {
        std::vector<Point> state(n),transport(n);
        for(int k=0;k<n;k++) for(int a=0;a<3;a++) {
            auto x=velocity[k][a],w=flux[k][a];
            state[k][a]=x.v+h*x.d;
            transport[k][a]=w.v+h*w.d;
        }
        gpu::DeviceArray<Point> w,f,r(n);
        w.upload(state);f.upload(transport);
        Momentum<double> primal;
        primal.evaluate(g,w.data(),f.data(),nullptr,.001,.5,r.data(),true);
        return r.download();
    };
    constexpr double h=1.e-6;
    auto lo=step(-h),hi=step(h);
    double err=0.,ref=0.;
    for(int k=0;k<n;k++) for(int a=0;a<3;a++) {
        double d=(hi[k][a]-lo[k][a])/(2*h);
        err+=std::pow(ad[k][a].d-d,2);ref+=d*d;
    }
    std::cout<<"reversal_derivative="<<sqrt(err/ref)<<'\n';
    require(sqrt(err/ref)<1.e-8,"full flux reversal derivative");
}

FaceIntegrals faceReference(Grid g,const std::vector<Point>& u,const std::vector<Point>& flow,
                            const std::vector<Stress<double>>& stress,double nu,
                            const std::vector<bool>& whole={},bool smooth=false) {
    auto faces=fetch(g.faces,6*g.count);
    auto cells=fetch(g.cells,g.count);
    FaceIntegrals result;
    // Independently integrate over each physical piece exactly once.
    for(int c=0;c<g.count;c++) for(int f=0;f<6;f++) {
        const auto& face=faces[6*c+f];
        if(face.piece==4 || (face.piece==-1 && f%2==0)) continue;
        int j=face.neighbor[0];
        if(!whole.empty() && !(whole[c] && whole[j])) continue;
        double h=cells[c].h;
        for(int t=0;t<9;t++) {
            int k=nodes*c+node(f/2,2*(f%2),t%3,t/3);
            double mu=0;
            Point other{};
            for(int b=0;b<9;b++) {
                int l=nodes*j+node(f/2,2-2*(f%2),b%3,b/3);
                double p=face.piece<0 ? double(t==b) :
                    basis(b%3,0.5*(face.piece%2)+0.25*(t%3))*
                    basis(b/3,0.5*(face.piece/2)+0.25*(t/3));
                for(int d=0;d<3;d++) other[d]+=p*u[l][d];
                mu+=(face.piece<0 ? p : weight(b%3)*weight(b/3))*stress[l].eddy;
            }
            double alpha=0.5*sqrt(flow[k][f/2]*flow[k][f/2]+1e-28);
            double penalty=6/h*(nu+0.5*(stress[k].eddy+mu));
            double c=stabilization*sqrt(0.5*(square(other)+square(u[k]))+1e-24);
            if(smooth) alpha=.5*smoothSpeed(flow[k][f/2],c/stabilization);
            double area=weight(t%3)*weight(t/3)*h*h;
            result.mean+=area*std::abs(.5*(other[f/2]+u[k][f/2]));
            for(int d=0;d<3;d++) other[d]-=u[k][d];
            result.jump+=area*std::abs(other[f/2]);
            result.power+=area*((alpha+penalty)*square(other)+c*other[f/2]*other[f/2]);
        }
    }
    return result;
}
}
int main() {
    std::cout<<std::setprecision(12)<<std::unitbuf;
    model();
    reversal();
    Forest forest({6,3,1});
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    gpu::DeviceArray<Frame> frame(1);
    setFrame({},step.data(),1,frame.data());
    forest.update(frame.data());
    Topology mesh;
    mesh.assign(forest.mesh());
    auto g=mesh.view();
    auto cells=fetch(g.cells,g.count);
    int count=g.count*nodes;
    std::mt19937 gen(9457);
    auto random=[&]() { return std::uniform_real_distribution<double>(-1.,1.)(gen); };
    std::vector<Point> u(count);
    for(auto& x:u) x={random(),random(),random()};
    compareForms(g,u);
    rateDerivative(g,u);
    gpu::DeviceArray<Point> field,rt(count),result(count);
    field.upload(u);
    gpu::DeviceArray<double> w;
    w.upload(std::vector<double>(count,1.));
    Projection solver({1e-13,800});
    solver.prepare(g,w.data());
    solver.project(field.data());
    require(!fetch(solver.stats(),1)[0].failures,"pressure projection");
    reconstructFlux(g,field.data(),rt.data());
    auto flow=rt.download();
    Momentum<double> momentum;
    field.upload(std::vector<Point>(count,{1,0.25,-0.5}));
    momentum.evaluate(g,field.data(),rt.data(),nullptr,0.001,0.5,result.data());
    double freeStream=0;
    for(auto x:result.download()) freeStream=std::max(freeStream,sqrt(square(x)));
    std::cout<<"leaves="<<g.count<<" mortars="<<g.mortarCount<<" uniform_max="<<freeStream<<'\n';
    require(g.mortarCount>0 && freeStream<1e-8,"constant transport on nonconforming mesh");
    field.upload(u);
    for(bool smooth:{false,true}) for(double cw:{0.,0.5}) {
        double nu=cw>0 ? 0.001 : 0;
        momentum.evaluate(g,field.data(),rt.data(),nullptr,nu,cw,result.data(),smooth);
        auto rate=result.download();
        auto stress=fetch(momentum.stress(),count);
        long double power=0,sgs=0,visc=0,divLoss=0;
        long double divL1[2]{},speedL1[2]{},vol[2]{};
        std::vector<bool> whole(g.count);
        for(int c=0;c<g.count;c++) whole[c]=(c%5!=0);
        Point mean{};
        for(int k=0;k<count;k++) {
            double a=mass(k%27)*std::pow(cells[k/27].h,3);
            require(std::isfinite(stress[k].eddy) && stress[k].eddy>=0,"nonnegative eddy viscosity");
            for(int i=0;i<3;i++) {
                mean[i]+=a*rate[k][i];
                power+=a*u[k][i]*rate[k][i];
            }
            double div=0;
            for(int axis=0;axis<3;axis++) {
                int i=coordinate(k%27,axis);
                for(int l=0;l<3;l++)
                    div+=u[k+(l-i)*stride(axis)][axis]*deriv(i,l)/cells[k/27].h;
            }
            for(int m=0;m<=int(whole[k/27]);m++) {
                divL1[m]+=a*std::abs(div);
                speedL1[m]+=a*sqrt(square(u[k]));
                vol[m]+=a;
            }
            divLoss+=a*(stabilization/3)*cells[k/27].h*sqrt(square(u[k])+1e-24)*div*div;
            sgs+=2*a*stress[k].eddy*stress[k].strain2;
            visc+=2*a*nu*stress[k].strain2;
        }
        auto all=faceReference(g,u,flow,stress,nu,{},smooth);
        double faces=all.power;
        double defect=power+faces+sgs+visc+divLoss;
        Monitor<double> monitor;
        auto device=monitor.collect(g,field.data(),field.data(),rt.data(),result.data(),
            momentum.stress(),nullptr,.001,nu,step.data(),0,solver.stats(),smooth);
        auto stats=fetch(device,1)[0];
        require(stats.budgetValid && stats.finite,"unmasked DG budget must be available");
        auto verify=[&](const Report& r,FaceIntegrals f,int part) {
            closeTo(r.wholeFluidVolume,vol[part],1e-12,"whole fluid volume");
            closeTo(r.divergenceL1,divL1[part],1e-11,"L1 velocity divergence");
            closeTo(r.speedL1,speedL1[part],1e-12,"L1 velocity norm");
            closeTo(r.normalJumpL1,f.jump,1e-10,"normal jump");
            closeTo(r.normalMeanL1,f.mean,1e-10,"mean trace");
        };
        verify(stats,all,0);
        // One excluded node must remove its entire cell and every
        // incident physical face, including nonconforming pieces.
        std::vector<Boundary<double>> mask(count);
        for(int k=0;k<count;k++) {
            bool valid=whole[k/27] || k%27!=13;
            mask[k].distance=valid ? .1 : -.1;
            mask[k].mu0=valid;
        }
        gpu::DeviceArray<Boundary<double>> band;
        band.upload(mask);
        device=monitor.collect(g,field.data(),field.data(),rt.data(),result.data(),
            momentum.stress(),band.data(),.001,nu,step.data(),0,solver.stats(),smooth);
        auto partial=fetch(device,1)[0];
        require(!partial.budgetValid && partial.finite,"masked diagnostics");
        verify(partial,faceReference(g,u,flow,stress,nu,whole,smooth),1);
        closeTo((stats.upwindLoss+stats.jumpLoss+stats.normalLoss-faces)/(1+faces),0,1e-11,
                "GPU surface loss");
        closeTo((stats.gradDivLoss-divLoss)/(1+divLoss),0,1e-11,"GPU grad-div loss");
        closeTo(stats.budgetError/(1+std::abs(power)),0,1e-11,"GPU budget closure");
        std::cout<<"smooth="<<smooth<<" cw="<<cw<<" net_momentum="<<sqrt(square(mean))<<" dE="<<power
                 <<" face_loss="<<faces<<" SGS="<<sgs<<" molecular="<<visc
                 <<" grad_div="<<divLoss<<" budget="<<defect<<'\n';
        require(sqrt(square(mean))<1e-10 && power<0,"momentum conservation or dissipation");
        require(cw==0 ? sgs==0 : sgs>0,"SGS budget");
        closeTo(defect/(1+std::abs(power)),0,1e-11,"split DG energy balance");
    }
}
