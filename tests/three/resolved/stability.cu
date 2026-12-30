#include "three/resolved/solver.cuh"
#include "check.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>

using namespace arborflow::three;
using namespace arborflow::three::resolved;
namespace {
constexpr double nu=1./543.496;

__global__ void seed(Mesh m,Point* u) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.links.count*nodes)return;
    u[i]=m.layer(i/nodes).fixed(i%nodes)?Point{}:Point{sin(.73*i),cos(.39*i),sin(.31*i)};
}

__global__ void difference(Mesh m,Point* a,const Point* b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.links.count*nodes)return;
    a[i]=m.layer(i/nodes).fixed(i%nodes)?Point{}:b[i]-a[i];
}

// Evaluate the Rayleigh quotient and the actual gain in the same
// mass norm. The normalization used for power iteration stays on device.
__global__ void measure(Mesh m,const Point* x,const Point* y,Point* unit,Point* sums) {
    int n=m.links.count*nodes,k=threadIdx.x;
    Point v{};
    for(int i=k;i<n;i+=threads) {
        double w=m.layer(i/nodes).volume*mass(i%nodes);
        v.x+=w*dot(x[i],x[i]);v.y+=w*dot(x[i],y[i]);v.z+=w*dot(y[i],y[i]);
    }
    __shared__ Point buf[threads];
    buf[k]=v;
    for(int i=threads/2;i;i/=2) {
        __syncthreads();
        if(k<i)buf[k]=buf[k]+buf[k+i];
    }
    __syncthreads();
    if(!k)*sums=buf[0];
    if(unit)for(int i=k;i<n;i+=threads)unit[i]=y[i]*(1./sqrt(buf[0].z));
}

__global__ void scale(Point* u,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)u[i]=u[i]*1.e-8;
}

void check(int pieces,bool cubic) {
    // A periodic tile of the 48 x 40 case. Keep both tangential
    // pitches and every wall-normal layer, including the 2:1 interfaces.
    Layout layout{2,2,8,6,pieces,pieces==4?1.0583005244258363:1.12,
                  2.*pi*2./48.,pi*2./40.,cubic};
    ChannelGrid grid(layout);
    auto m=grid.view();
    Projection<double> projection(m);
    Momentum<double> op(m);
    int n=m.links.count*nodes;
    gpu::DeviceArray<Point> x(n),y(n),transport(n),other(n),sums(1);
    seed<<<blocks(n),threads>>>(m,x.data());
    projection.apply(x.data());
    for(int k=0;k<512;k++) {
        projectedTransport(m,x.data(),transport.data());
        op.evaluate(x.data(),transport.data(),nu,0.,y.data());
        op.evaluate(x.data(),transport.data(),0.,0.,other.data());
        difference<<<blocks(n),threads>>>(m,y.data(),other.data());
        projection.apply(y.data());
        measure<<<1,threads>>>(m,x.data(),y.data(),y.data(),sums.data());
        x.swap(y);
    }
    auto p=sums.download()[0];
    double lambda=p.y/p.x;
    double residual=sqrt(std::max(0.,1.-p.y*p.y/(p.x*p.z)));
    require(lambda>0. && std::isfinite(lambda) && residual<.01,"viscous mode convergence");
    scale<<<blocks(n),threads>>>(x.data(),n);
    for(double dt:{.00005,.000025}) {
        // No background flow or driving force. The infinitesimal
        // perturbation still runs through the full three RK stages.
        Solver<double> flow(layout,{nu,.5,{},dt});
        flow.initialize(x.data());
        flow.advance(1);
        measure<<<1,threads>>>(m,x.data(),flow.velocity(),nullptr,sums.data());
        gpu::check(cudaGetLastError(),"resolved diffusion gain");
        auto q=sums.download()[0];
        double gain=sqrt(q.z/q.x),a=dt*lambda;
        double predicted=std::abs(1.-a*(1.-a*(.5-a/6.)));
        std::cout<<"pieces="<<pieces<<" cubic="<<cubic<<" lambda="<<lambda
                 <<" residual="<<residual<<" dt="<<dt<<" predicted="<<predicted<<" gain="<<gain<<'\n';
        require(std::abs(gain-predicted)<.001,"SSPRK3 gain disagrees with molecular diffusion");
        if(pieces==2 || dt<.00005)require(gain<1.,"tested mode grew at the reduced step");
    }
}
}

int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    for(int pieces:{2,4})for(bool cubic:{false,true})check(pieces,cubic);
}
