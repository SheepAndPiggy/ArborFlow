#include <arborflow/three/solver.cuh>
#include "three/basis.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>
using namespace arborflow::three;
namespace {
__host__ __device__ Point abc(Point x) {
    double a=2*pi*x.x,b=2*pi*x.y,c=2*pi*x.z;
    return {.5*(sin(c)+cos(b)),.5*(sin(a)+cos(c)),.5*(sin(b)+cos(a))};
}
__global__ void seed(Grid g, Point* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<27*g.count) u[k]=abc(g.cells[k/27].node(k%27));
}
void init(Grid g,const Options&,Point* u) {
    seed<<<blocks(27*g.count),threads>>>(g,u);
}
struct Sample {
    std::vector<Cell> grid;
    std::vector<Point> field;
    Report report;
    double pressureQ1=0,pressureQ2=0;
};
Sample run(int roots,int steps,double time,double nu,bool pressure=false) {
    Options c;
    c.immersed=false;
    c.grid={roots,2,1};
    c.adaptEvery=0;
    c.dt=time/steps;
    c.viscosity=nu;
    c.wale=0;
    c.pressure.tolerance=1e-12;
    Flow solver(c,init);
    solver.advance(steps);
    auto g=solver.grid();
    Sample s;
    s.report=solver.report();
    require(s.report.finite && s.report.mortars>0 && !s.report.pressure.failures
            && s.report.weakDivergence<1e-7,"ABC solve");
    s.grid.resize(g.count);
    s.field.resize(g.count*27);
    gpu::check(cudaMemcpy(s.grid.data(),g.cells,g.count*sizeof(Cell),cudaMemcpyDeviceToHost),"test grid");
    gpu::check(cudaMemcpy(s.field.data(),solver.velocity(),g.count*27*sizeof(Point),cudaMemcpyDeviceToHost),"test field");
    if(pressure) {
        std::vector<double> q(8*g.count);
        gpu::check(cudaMemcpy(q.data(),solver.pressureImpulse(),q.size()*sizeof(double),
                              cudaMemcpyDeviceToHost),"ABC pressure modes");
        gpu::DeviceArray<double> field(27*g.count);
        solver.pressureField(field.data());
        auto high=field.download();
        long double l1=0,l2=0;
        for(int i=0;i<g.count;i++) for(int j=0;j<27;j++) {
            auto v=abc(s.grid[i].node(j));
            double exact=(.375-.5*(v.x*v.x+v.y*v.y+v.z*v.z))*exp(-8*pi*pi*nu*time);
            double low=0;
            for(int m=0;m<8;m++) {
                double term=q[8*i+m]/c.dt;
                for(int a=0;a<3;a++) if(m&(1<<a))
                    term*=sqrt(3.)*(coordinate(j,a)-1);
                low+=term;
            }
            double w=mass(j)*std::pow(s.grid[i].h,3);
            l1+=w*(low-exact)*(low-exact);
            l2+=w*std::pow(high[27*i+j]-exact,2);
        }
        s.pressureQ1=sqrt(l1);
        s.pressureQ2=sqrt(l2);
    }
    return s;
}
double error(const Sample& s,const Sample* r,double decay) {
    long double total=0;
    for(size_t j=0;j<s.field.size();j++) {
        const auto& c=s.grid[j/27];
        auto ref=r ? r->field.at(j) : abc(c.node(j%27));
        for(int i=0;i<3;i++) {
            double d=s.field[j][i]-decay*ref[i];
            total+=c.h*c.h*c.h*mass(j%27)*d*d;
        }
    }
    return sqrt(total);
}
}
int main(int argc,char** argv) {
    std::cout<<std::unitbuf<<std::setprecision(12);
    int base=argc>1 ? std::stoi(argv[1]) : 4;
    require(base>=2 && base<=12,"expected base 2..12");
    double last=0,order=0,lastPressure=0,pOrder=0;
    constexpr double nu=.002, t=.01;
    // Choose dt once from the finest leaf, then keep it fixed for
    // the complete spatial sweep, including the coarsest two cases.
    int finest=8*base;
    int fixedSteps=std::max(20,(20*finest*finest+1023)/1024);
    for(int n:{base,2*base,4*base,8*base}) {
        auto s=run(n,fixedSteps,t,nu,true);
        double current=error(s,nullptr,exp(-4*pi*pi*nu*t));
        if(last) order=log2(last/current);
        if(lastPressure) pOrder=log2(lastPressure/s.pressureQ2);
        lastPressure=s.pressureQ2;
        std::cout<<"ABC roots="<<n<<" leaves="<<s.grid.size()<<" mortars="<<s.report.mortars
                 <<" steps="<<fixedSteps<<" L2="<<current<<" order="<<order
                 <<" p_q1="<<s.pressureQ1<<" p_q2="<<s.pressureQ2<<" p_order="<<pOrder
                 <<" fluid_div="<<s.report.fluidDivergence
                 <<" weak="<<s.report.weakDivergence<<'\n';
        last=current;
    }
    bool spatial=order>2 && last<5e-4;
    bool pressure=pOrder>1.8 && lastPressure<1.e-3;
    Sample prev;
    last=0; order=0;
    for(int steps:{5,10,20,40,80}) {
        auto s=run(6,steps,.01,.01);
        if(!prev.grid.empty()) {
            double current=error(s,&prev,1);
            if(last) order=log2(last/current);
            std::cout<<"ABC steps="<<steps<<" delta="<<current<<" time_order="<<order<<'\n';
            last=current;
        }
        prev=std::move(s);
    }
    require(spatial,"ABC spatial order");
    require(pressure,"ABC pressure accuracy");
    require(order>1.85 && order<2.15,"ABC temporal order");
}
