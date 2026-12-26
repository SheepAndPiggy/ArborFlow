#include <diffibm/three/solver.cuh>
#include "three/forest.cuh"
#include "three/mixed.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>

using namespace diffibm::three;
using diffibm::Dual;
namespace {
__global__ void pressureGradient(Grid g,double dt,Tangent* v) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    auto p=g.cells[k/nodes].node(k%nodes);
    double f=-dt*2*pi*sin(2*pi*(p.y-.25));
    v[k]={0,Dual(f,f),0};
}
void initial(Grid g,const Options& o,Tangent* v) {
    pressureGradient<<<blocks(g.count*nodes),threads>>>(g,o.dt,v);
}
__global__ void plates(Grid g,double eps,Boundary<Dual>* b) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*g.count) return;
    double d=g.cells[k/nodes].node(k%nodes).y-.5;
    Boundary<Dual> q{};
    q.normal.y=d<0 ? 1 : -1;
    b[k]=moments(q,Dual(.25-fabs(d)),eps);
}
void wall(Grid g,const Frame*,double eps,const int*,double,Boundary<Dual>* b) {
    plates<<<blocks(g.count*nodes),threads>>>(g,eps,b);
}
struct Error { double full,strip,fraction; };
Error study(int roots,int level,unsigned layers) {
    require(roots>=4 && roots<=128 && !(roots%4) && level>=2 && level<=8 && layers>0,"pressure grid");
    Options o;
    o.grid={roots,level,layers};
    mesh::Geometry shape;
    for(double d:{.25,.75}) {
        unsigned start=shape.positions.size();
        for(int i=0;i<4;i++) shape.positions.push_back({double(i%2),d,double(i/2)});
        shape.triangles.push_back({start,start+1,start+2});
        shape.triangles.push_back({start+1,start+3,start+2});
    }
    Forest forest(o.grid);
    surface::SurfaceData surface;
    surface.build(shape,{},false);
    forest.update(surface.view());
    DifferentiableFlow flow(o,forest.mesh(),initial,wall);
    Grid g=flow.grid();
    auto before=flow.report();
    gpu::DeviceArray<Dual> field(nodes*g.count);
    flow.pressureField(field.data());
    auto high=field.download();
    auto after=flow.report();
    require(g.mortarCount>0 && before.finite && !after.pressure.failures &&
            before.pressure.calls==after.pressure.calls &&
            before.energy.v==after.energy.v,"observation changed projection");
    std::vector<Cell> cells(g.count);
    std::vector<Pressure> q(g.count);
    gpu::check(cudaMemcpy(cells.data(),g.cells,sizeof(Cell)*g.count,cudaMemcpyDeviceToHost),"geometry");
    gpu::check(cudaMemcpy(q.data(),flow.pressureImpulse(),sizeof(Pressure)*g.count,cudaMemcpyDeviceToHost),"pressure");

    double err[2]{},near[2]{},area=0,norm=0,mean=0,derivative=0;
    for(int c=0;c<g.count;c++) {
        double d=cells[c].h;
        bool fluid=fabs(cells[c].lo.y+.5*d-.5)<.25;
        double avg=0;
        for(int j=0;j<nodes;j++) {
            double a=0;
            for(int m=0;m<8;m++) {
                double b=q[c].v[m];
                for(int i=0;i<3;i++) if(m&(1<<i)) b*=rt3*(coordinate(j,i)-1);
                a+=b/o.dt;
            }
            auto p=high[c*nodes+j];
            derivative=std::max(derivative,fabs(p.v-p.d));
            avg+=mass(j)*p.v;
            if(!fluid) continue;
            auto y=cells[c].node(j).y;
            double exact=cos(2*pi*(y-.25));
            double w=d*d*d*mass(j);
            norm+=w*exact*exact;
            double values[]={a,p.v};
            for(int i=0;i<2;i++) {
                double e=values[i]-exact;
                err[i]+=w*e*e;
                if(.25-fabs(y-.5)<before.minH-1e-12) {
                    near[i]+=w*e*e;
                    if(!i) area+=w;
                }
            }
        }
        mean=std::max(mean,fabs(avg-q[c].v[0]/o.dt));
    }
    std::cout<<"roots="<<roots<<" level="<<level<<" layers="<<layers<<" leaves="<<g.count
             <<" Q1="<<sqrt(err[0]/norm)<<" Q2="<<sqrt(err[1]/norm)
             <<" strip1="<<sqrt(near[0]/area)<<" strip2="<<sqrt(near[1]/area)
             <<" mean_max="<<mean<<" tangent_max="<<derivative<<'\n';
    require(mean<1e-10 && derivative<1e-8,"mean or amplitude sensitivity");
    require(err[1]<err[0] && near[1]<near[0],"pressure reconstruction accuracy");
    double roots3=double(roots)*roots*roots;
    return {sqrt(err[1]/norm),sqrt(near[1]/area),(g.count-roots3)/(7.*roots3)};
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(10);
    if(argc==4) study(std::stoi(argv[1]),std::stoi(argv[2]),std::stoi(argv[3]));
    else if(argc==1) {
        // Double the layer count along with the roots, holding the
        // physical width of the refined region fixed.
        auto a=study(16,2,1),b=study(32,2,2);
        closeTo(a.fraction,.25,1e-12,"reference refined volume");
        closeTo(b.fraction,a.fraction,1e-12,"refinement width changed");
        std::cout<<"full_order="<<log2(a.full/b.full)
                 <<" strip_order="<<log2(a.strip/b.strip)<<'\n';
        require(b.full<.36*a.full && b.strip<.36*a.strip,"pressure convergence");
    } else throw std::invalid_argument("expected roots level layers");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
