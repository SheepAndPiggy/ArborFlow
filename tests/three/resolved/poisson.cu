#include "three/resolved/operators.cuh"
#include "three/resolved/poisson.cuh"
#include "check.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <random>
#include <vector>
using namespace arborflow::three;
using namespace arborflow::three::resolved;
namespace {
__global__ void forward(Mesh m,const Pressure* p,Point* u,bool subtract) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<m.links.count*nodes) {
        auto g=grad(m,p,k/nodes,k%nodes);
        u[k]=subtract ? u[k]-g : g;
    }
}
__global__ void back(Mesh m,const Point* u,Pressure* b) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<m.links.count)b[c]=negativeDivergence(m,u,c);
}
__global__ void checkFlux(Mesh m,const Point* v,double* err) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=m.links.count*nodes)return;
    int c=k/nodes,i=k%nodes;
    double d=0;
    for(int a=0;a<3;a++) {
        int j=coordinate(i,a);
        for(int l=0;l<3;l++)d+=m.layer(c).inv[a]*deriv(j,l)*v[k+(l-j)*stride(a)][a];
    }
    err[k]=d;
}

void verify(Layout l,bool bench=false) {
    ChannelGrid mesh(l);
    auto m=mesh.view();
    int n=l.count(),N=n*nodes;
    std::cout<<"nx="<<l.nx<<" nz="<<l.nz<<" elements="<<n<<" stretch="<<l.ratio;
    Poisson solver(m);
    std::vector<Layer> layer(l.layers());
    gpu::check(cudaMemcpy(layer.data(),m.layers,sizeof(Layer)*layer.size(),cudaMemcpyDeviceToHost),"test layers");
    std::mt19937 generator(441);
    std::uniform_real_distribution<double> rnd(-1,1);
    std::vector<Pressure> exact(n);
    for(auto& p:exact) for(auto& q:p.v)q=rnd(generator);
    gpu::DeviceArray<Pressure> p(n),q(n),rhs(n),diff(n);
    gpu::DeviceArray<Point> u(N),flux(N);
    gpu::DeviceArray<double> err(N);
    p.upload(exact);
    forward<<<blocks(N),threads>>>(m,p.data(),u.data(),false);
    conform(m,u.data());
    back<<<blocks(n),threads>>>(m,u.data(),rhs.data());
    solver.solve(rhs.data(),q.data());
    auto r=q.download();
    double gauge=r[0].v[0]-exact[0].v[0],maxQ=0.;
    for(int c=0;c<n;c++) for(int i=0;i<8;i++) {
        double e=r[c].v[i]-exact[c].v[i]-(i==0 ? gauge : 0.);
        require(std::isfinite(e),"nonfinite Poisson solution");
        maxQ=std::max(maxQ,std::abs(e));
    }
    std::vector<Point> state(N);
    for(int k=0;k<N;k++) if(!layer[m.layerIndex(k/nodes)].fixed(k%nodes))
        state[k]={rnd(generator),rnd(generator),rnd(generator)};
    u.upload(state);
    conform(m,u.data());
    back<<<blocks(n),threads>>>(m,u.data(),rhs.data());
    solver.solve(rhs.data(),q.data());
    forward<<<blocks(N),threads>>>(m,q.data(),u.data(),true);
    conform(m,u.data());
    back<<<blocks(n),threads>>>(m,u.data(),diff.data());
    reconstructFlux(m.links,u.data(),flux.data());
    checkFlux<<<blocks(N),threads>>>(m,flux.data(),err.data());
    auto b=rhs.download(),d=diff.download();
    double worst=0;
    for(double e:err.download()) {
        require(std::isfinite(e),"nonfinite flux divergence");
        worst=std::max(worst,std::abs(e));
    }
    auto out=u.download();
    // A second normal projection must be the identity. Also measure
    // the composition error below in the original physical mass.
    conform(m,u.data());
    auto again=u.download();
    double normal=0;
    for(int k=0;k<N;k++)for(int a=0;a<3;a++)
        normal=std::max(normal,std::abs(out[k][a]-again[k][a]));
    closeTo(normal,0.,1.e-12,"normal projection idempotence");
    long double norm=0,relative=0,energy=0,orthogonal=0;
    for(int c=0;c<n;c++) {
        auto& a=layer[m.layerIndex(c)];
        for(int j=0;j<8;j++) {
            norm+=b[c].v[j]*b[c].v[j]/a.volume;
            relative+=d[c].v[j]*d[c].v[j]/a.volume;
        }
        for(int j=0;j<nodes;j++)for(int t=0;t<3;t++) {
            double v=out[c*nodes+j][t];
            if(a.fixed(j)) closeTo(v,0,0,"wall changed by projection");
            energy+=v*v*mass(j)*a.volume;
            orthogonal+=v*(state[c*nodes+j][t]-v)*mass(j)*a.volume;
        }
    }
    double rel=std::sqrt(relative/norm),work=std::abs(orthogonal/energy);
    std::cout<<" max_q="<<maxQ<<" weak_rel="<<rel<<" flux_max="<<worst<<" work="<<work
             <<" reapply="<<normal<<" bytes="<<solver.bytes();
    if(bench) {
        cudaEvent_t a,z;
        gpu::check(cudaEventCreate(&a),"start");
        gpu::check(cudaEventCreate(&z),"finish");
        std::array<float,7> t;
        // Reference cost of one matrix-free B Pn G. Not a timed iterative
        // solve or an estimate of its iteration count.
        for(auto& ms:t) {
            gpu::check(cudaEventRecord(a),"record");
            for(int i=0;i<20;i++) {
                forward<<<blocks(N),threads>>>(m,p.data(),u.data(),false);
                conform(m,u.data());
                back<<<blocks(n),threads>>>(m,u.data(),diff.data());
            }
            gpu::check(cudaEventRecord(z),"record");
            gpu::check(cudaEventSynchronize(z),"sync");
            gpu::check(cudaEventElapsedTime(&ms,a,z),"elapsed");
        }
        std::sort(t.begin(),t.end());
        std::cout<<" reference_action_ms="<<t[3]/20.;
        for(auto& ms:t) {
            gpu::check(cudaEventRecord(a),"record");
            for(int i=0;i<20;i++)solver.solve(rhs.data(),q.data());
            gpu::check(cudaEventRecord(z),"record");
            gpu::check(cudaEventSynchronize(z),"sync");
            gpu::check(cudaEventElapsedTime(&ms,a,z),"elapsed");
        }
        std::sort(t.begin(),t.end());
        std::cout<<" solve_ms="<<t[3]/20.;
        cudaEventDestroy(z); cudaEventDestroy(a);
    }
    std::cout<<'\n';
    require(maxQ<1.e-8 && rel<1.e-10 && worst<1.e-7 && work<1.e-11,"pressure verification");
}
}
int main(int argc,char**) {
    std::cout<<std::setprecision(9)<<std::unitbuf;
    verify({3,5,1,1,1,1.,4.,3.});
    verify({4,3,2,2,3,1.25,4.,4.});
    verify({7,8,5,3,2,1.28});
    verify({12,10,6,4,2,1.16},argc>1);
    if(argc>1) {
        verify({24,24,5,3,2,1.26},true);
        verify({32,32,8,4,2,1.15},true);
    }
}
