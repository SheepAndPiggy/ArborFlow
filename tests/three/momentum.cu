#include "three/forest.cuh"
#include "three/report.cuh"
#include "three/momentum.cuh"
#include "three/projection.cuh"
#include "three/mortar.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>
#include <random>
using namespace diffibm::three;
namespace {
__global__ void probes(diffibm::Dual* out) {
    using D=diffibm::Dual;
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

void model() {
    gpu::DeviceArray<diffibm::Dual> values(5);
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
FaceIntegrals faceReference(Grid g,const std::vector<Point>& u,const std::vector<Point>& flow,
                            const std::vector<Stress<double>>& stress,double nu,
                            const std::vector<bool>& whole={}) {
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
    for(double cw:{0.,0.5}) {
        double nu=cw>0 ? 0.001 : 0;
        momentum.evaluate(g,field.data(),rt.data(),nullptr,nu,cw,result.data());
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
        auto all=faceReference(g,u,flow,stress,nu);
        double faces=all.power;
        double defect=power+faces+sgs+visc+divLoss;
        Monitor<double> monitor;
        auto device=monitor.collect(g,field.data(),field.data(),rt.data(),result.data(),
            momentum.stress(),nullptr,.001,nu,step.data(),0,solver.stats());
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
            momentum.stress(),band.data(),.001,nu,step.data(),0,solver.stats());
        auto partial=fetch(device,1)[0];
        require(!partial.budgetValid && partial.finite,"masked diagnostics");
        verify(partial,faceReference(g,u,flow,stress,nu,whole),1);
        closeTo((stats.upwindLoss+stats.jumpLoss+stats.normalLoss-faces)/(1+faces),0,1e-11,
                "GPU surface loss");
        closeTo((stats.gradDivLoss-divLoss)/(1+divLoss),0,1e-11,"GPU grad-div loss");
        closeTo(stats.budgetError/(1+std::abs(power)),0,1e-11,"GPU budget closure");
        std::cout<<"cw="<<cw<<" net_momentum="<<sqrt(square(mean))<<" dE="<<power
                 <<" face_loss="<<faces<<" SGS="<<sgs<<" molecular="<<visc
                 <<" grad_div="<<divLoss<<" budget="<<defect<<'\n';
        require(sqrt(square(mean))<1e-10 && power<0,"momentum conservation or dissipation");
        require(cw==0 ? sgs==0 : sgs>0,"SGS budget");
        closeTo(defect/(1+std::abs(power)),0,1e-11,"split DG energy balance");
    }
}
