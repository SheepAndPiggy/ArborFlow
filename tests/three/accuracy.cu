#include <diffibm/three/solver.cuh>
#include "three/basis.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>
using namespace diffibm::three;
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
};
Sample run(int roots,int steps,double time,double nu) {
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
    double last=0,order=0;
    constexpr double nu=.002, t=.01;
    for(int n:{base,2*base,4*base,8*base}) {
        auto s=run(n,20,t,nu);
        double current=error(s,nullptr,exp(-4*pi*pi*nu*t));
        if(last) order=log2(last/current);
        std::cout<<"ABC roots="<<n<<" leaves="<<s.grid.size()<<" mortars="<<s.report.mortars
                 <<" L2="<<current<<" order="<<order<<" fluid_div="<<s.report.fluidDivergence
                 <<" weak="<<s.report.weakDivergence<<'\n';
        last=current;
    }
    bool spatial=order>2 && last<5e-4;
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
    require(order>1.85 && order<2.15,"ABC temporal order");
}
