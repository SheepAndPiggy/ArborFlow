#include "ring_fixture.cuh"
#include "three/sharp/momentum.cuh"
#include "check.hpp"
#include <iomanip>
#include <string_view>

using namespace sharp_test;
namespace {
constexpr double nu=.0012;
struct Quiet {
    __device__ Point force(Point,double) const {return {};}
    __device__ Point velocity(Point,double) const {return {};}
};
__global__ void seed(Space<double> s,Point* x) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=s.domain.count*nodes)return;
    x[i]=i%nodes<s.mass[i/nodes].first()?Point{}:Point{sin(.31*i),sin(.83*i),cos(.62*i)};
}
__global__ void difference(int n,Point* y,const Point* x) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)y[i]=x[i]-y[i];
}
__global__ void normalize(int n,Point* v,const Point* y,double2* stats) {
    int i=threadIdx.x;
    __shared__ Point partial[threads];
    Point a{};
    for(int k=i;k<n;k+=threads) {
        a.x+=dot(v[k],v[k]);a.y+=dot(v[k],y[k]);a.z+=dot(y[k],y[k]);
    }
    partial[i]=a;
    for(int w=threads/2;w;w/=2) {
        __syncthreads();
        if(i<w)partial[i]=partial[i]+partial[i+w];
    }
    __syncthreads();
    auto b=partial[0];
    if(!i)*stats={b.y/b.x,sqrt(b.z/b.x)};
    for(int k=i;k<n;k+=threads)v[k]=y[k]*(1./sqrt(b.z));
}

// A power iteration on the projected constant-viscosity stiffness.
// Subtract two residuals of the very same vector so all advective and
// normal-jump terms cancel. This probes the actual production operator.
double measure(RingSpace<double>& g,int n,double h,int count,double threshold,bool rotating,
               Transport<double> diffusion) {
    arborflow::three::sharp::Gradient<double> matrix;
    auto op=matrix.build(g.s,true);
    Projection<double> pressure(op,true);
    Momentum<double> momentum(op);
    int size=g.s.domain.count*nodes;
    gpu::DeviceArray<Point> v(size),inviscid(size),viscous(size);
    gpu::DeviceArray<double2> stats(1);
    seed<<<blocks(size),threads>>>(g.s,v.data());
    pressure.project(v.data());
    double previous=0.;
    for(int i=1;i<=count;i++) {
        momentum.residual(v.data(),inviscid.data(),Quiet{},0.,0.,{0.,0.});
        momentum.residual(v.data(),viscous.data(),Quiet{},0.,0.,diffusion);
        difference<<<blocks(size),threads>>>(size,viscous.data(),inviscid.data());
        pressure.project(viscous.data(),nullptr,1.e-10,1.e-11,4096);
        normalize<<<1,threads>>>(size,v.data(),viscous.data(),stats.data());
        if(i==1 || i==count || i%16==0) {
            auto a=stats.download()[0];
            std::cout<<"n="<<n<<" groups="<<g.s.domain.count<<" frame="<<rotating<<" threshold="<<threshold
                     <<" laplace="<<(diffusion.form==Diffusion::Laplace)
                     <<" trace="<<(diffusion.penalty==Penalty::Trace)
                     <<" depth="<<h<<" it="<<i<<" rayleigh="<<a.x
                     <<" norm_ratio="<<a.y<<" rk3_ceiling="<<2.5127453266/a.x<<'\n';
            require(a.x>0 && std::isfinite(a.y) && a.x>=previous*(1.-1.e-8)
                    && a.x<=a.y*(1.+1.e-10),"non-dissipative or non-symmetric projected diffusion");
            previous=a.x;
        }
    }
    return previous;
}

double spectrum(int n,int count,double threshold=.2,bool rotating=false,
                Transport<double> diffusion={nu,0.}) {
    double h=.12/n;
    RingSpace<double> g(n,2,.5,.5,{.1871,.1871+h,.1871+3*h,.421-3*h,.421-h,.421},true,2,threshold,rotating);
    return measure(g,n,h,count,threshold,rotating,diffusion);
}

// A grazing inner band touches four fine roots at a transverse 2:1
// face. Attaching it to just one of them gives lambda ~6.51e5.
void grazing(int count) {
    constexpr double a=.1327,b=.2963,k=.5;
    RingSpace<double> grid(12,2,.3531,.4793,{a,a+.0263*k,a+.0613*k,b-.0473*k,b-.0233*k,b},
                           true,2,.35,true,true);
    auto& m=grid.s.domain;
    auto pieces=copy(m.mesh.cells,m.mesh.count);
    auto groups=copy(m.group,m.mesh.count);
    auto faces=copy(m.mesh.faces,m.mesh.faceCount);
    int complete=0;
    for(const auto& p:pieces) {
        int same=0;
        for(int k=0;k<p.count;k++) {
            int id=p.face[k];
            auto& f=faces[std::abs(id)-1];
            int peer=id>0?f.right:f.left;
            if(peer>=0 && pieces[peer].layer==p.layer && p.height>1.5*pieces[peer].height &&
               groups[f.left]==groups[f.right] && !f.normal.z)++same;
        }
        if(same==4)++complete;
    }
    std::cout<<"covered_fans="<<complete<<'\n';
    require(complete>0,"no complete 2:1 support");
    double lambda=measure(grid,12,.0233*k,count,.35,true,{.001,0.,Diffusion::Laplace,Penalty::Trace});
    require(lambda*1.e-4<2.5127453266,"unstable thin layer mode");
}
}
int main(int argc,char** argv) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    if(argc>1 && std::string_view(argv[1])=="laplace") {
        require(argc==2 || (argc==3 && std::string_view(argv[2])=="frame"),"use laplace [frame]");
        for(double threshold:{.2,.3,.4,.5})for(auto method:{Penalty::Area,Penalty::Trace})
            spectrum(24,48,threshold,argc==3,{nu,0.,Diffusion::Laplace,method});
        return 0;
    }
    if(argc>1 && std::string_view(argv[1])=="support") {
        require(argc==2 || (argc==3 && std::string_view(argv[2])=="frame"),"use support [frame]");
        for(double threshold:{.2,.3,.4,.5})spectrum(24,48,threshold,argc==3);
        return 0;
    }
    if(argc>1 && std::string_view(argv[1])=="grazing") {
        grazing(80);
        return 0;
    }
    grazing(16);
    spectrum(4,8);
    if(argc>1)for(int n:{8,12,16,24})spectrum(n,64);
}
