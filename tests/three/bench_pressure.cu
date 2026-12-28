#include "three/forest.cuh"
#include "three/projection.cuh"
#include "check.hpp"
#include <array>
#include <algorithm>
#include <iomanip>
using namespace arborflow::three;
namespace {
__global__ void initial(Grid g, Point* u,double* w,double eps) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=27*g.count) return;
    auto x=g.cells[k/27].node(k%27);
    auto d=x-Point{.375,.5,.5};
    double t=fmin(1.,fmax(-1.,(sqrt(dot(d,d))-.125)/eps));
    double mu=0.5*(1+t+sin(pi*t)/pi);
    w[k]=1e-4+0.9999*mu;
    u[k]={mu*(1+0.1*sin(x.x*2*pi)),mu*sin(2*pi*x.z)*cos(2*pi*x.y),0};
}
__global__ void residual(Grid grid,const Point* u,double* err) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=grid.count) return;
    auto d=divergence(grid,u,c);
    double h=grid.cells[c].h;
    double e=0;
    for(auto m:d.v) e+=m*m;
    err[c]=e/(h*h*h);
}
struct Event {
    cudaEvent_t e;
    Event() { gpu::check(cudaEventCreate(&e),"event create"); }
    ~Event() { cudaEventDestroy(e); }
    void record() { gpu::check(cudaEventRecord(e),"record"); }
    double time(Event& start) {
        float ms;
        gpu::check(cudaEventElapsedTime(&ms,start.e,e),"elapsed");
        return ms;
    }
};
}
int main(int argc, char** argv) {
    std::cout<<std::setprecision(9)<<std::unitbuf;
    int roots=argc>1 ? std::stoi(argv[1]) : 8;
    int level=argc>2 ? std::stoi(argv[2]) : 3;
    Forest forest({roots,level,2});
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    gpu::DeviceArray<Frame> frame(1);
    setFrame({},step.data(),1,frame.data());
    forest.update(frame.data());
    Topology mesh;
    mesh.assign(forest.mesh());
    Grid g=mesh.view();
    int n=g.count;
    gpu::DeviceArray<Point> u(27*n);
    gpu::DeviceArray<double> w(27*n),err(n);
    double strength=argc>3 ? std::stod(argv[3]) : 0.5;
    Projection solver({1e-11,3000,strength});
    Event start,prepared,projected;
    std::array<double,5> setup{},solve{};
    for(int rep=-1;rep<5;rep++) {
        initial<<<blocks(n*27),threads>>>(g,u.data(),w.data(),1./(roots<<(level-1)));
        solver.clearStats();
        start.record();
        solver.prepare(g,w.data());
        prepared.record();
        solver.project(u.data());
        projected.record();
        residual<<<blocks(n),threads>>>(g,u.data(),err.data());
        SolveStats status;
        gpu::check(cudaMemcpy(&status,solver.stats(),sizeof(status),cudaMemcpyDeviceToHost),"bench status");
        double e=0;
        for(auto m:err.download()) e+=m;
        std::cout<<"roots="<<roots<<" level="<<level<<" beta="<<strength<<" leaves="<<n<<" run="<<rep
                 <<" setup_ms="<<prepared.time(start)<<" solve_ms="<<projected.time(prepared)
                 <<" iterations="<<status.iterations<<" weak="<<sqrt(e)<<" fails="<<status.failures<<'\n';
        require(!status.failures && sqrt(e)<1e-7,"benchmark pressure accuracy");
        if(rep>=0) {
            setup[rep]=prepared.time(start);
            solve[rep]=projected.time(prepared);
        }
    }
    std::sort(setup.begin(),setup.end());
    std::sort(solve.begin(),solve.end());
    std::cout<<"median roots="<<roots<<" level="<<level<<" beta="<<strength<<" leaves="<<n<<" setup_ms="<<setup[2]
             <<" matrix_bytes="<<solver.matrixBytes()<<" owner_bytes="<<solver.ownerBytes()<<" solve_ms="<<solve[2]<<" range="<<solve[0]<<","<<solve[4]<<'\n';
}
