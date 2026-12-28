#include "three/normal_band.cuh"
#include "three/surface.cuh"
#include "check.hpp"
#include <array>
#include <algorithm>
#include <iomanip>

using namespace arborflow::three;
using namespace arborflow::three::enrichment;
using arborflow::Dual;
namespace {
constexpr double h=1./64.,gap=5*h,reach=4.5*h;
constexpr int cap=12;
using Layers=Band<double,cap>;

mesh::Geometry plates(double y) {
    mesh::Geometry m;
    for(double z:{y,y+gap}) {
        unsigned i=m.positions.size();
        for(int j=0;j<4;j++) m.positions.push_back({.3+.4*(j%2),z,.3+.4*(j/2)});
        m.triangles.push_back({i,i+2,i+1});
        m.triangles.push_back({i+1,i+2,i+3});
    }
    return m;
}

__global__ void geometry(Grid g,Visibility view,double y,Layers* out,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    Point p{.35+.3*(i%256)/256.,y,.35+.3*((i/256)%256)/256.};
    Point n{0,1,0};
    double length=reach;
    if(i==0) length=gap+h;
    if(i==1) n={0,-1,0};
    if(i==2) n={.6,-.8,0};
    if(i==3) length=.9;
    if(i==4) n={0,0,0};
    if(i==5) {
        auto small=partition<double,2>(g,view,p,n,length,h/4);
        out[i]={};
        out[i].status=small.status;
        return;
    }
    out[i]=partition<double,cap>(g,view,p,n,length,h/4);
}
struct Viscosity {
    double scale;
    __device__ double operator()(double d) const {return enrichment::ratio(d*scale);}
};
template<Space space,bool matched>
__global__ void solve(const Layers* bands,double* out,int count,double scale,double velocity) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=count) return;
    double tau;
    if constexpr(matched) tau=matchedTraction(bands[i],scale,1.,.9/reach,velocity);
    else tau=enrichment::traction<space>(bands[i],scale,Viscosity{scale},.9/reach,velocity);
    if(threadIdx.x%32==0) out[i]=tau;
}
// Moving a layer endpoint changes its measure and the physical sampling
// sites. Use mismatched diffusivity to make the derivative non-trivial.
template<class T> struct Law {
    __device__ T operator()(T d) const { return 1.+d*d*1250.; }
};
template<class T> __global__ void moving(T d,T* x) {
    Band<T,cap> b{};
    b.status=BandStatus::Valid;
    b.count=3;
    b.end[0]=d;
    b.end[1]=.04;
    b.end[2]=.08;
    auto a=enrichment::traction<Space::Enriched>(b,T(1300.),Law<T>{},T(2.),T(.01));
    if(!threadIdx.x) *x=a;
}
template<class T> T response(T d) {
    gpu::DeviceArray<T> out(1);
    moving<<<1,32>>>(d,out.data());
    return out.download()[0];
}
template<class Launch> void timeKernel(const char* name,Launch launch) {
    cudaEvent_t a,b;
    gpu::check(cudaEventCreate(&a),"event");
    gpu::check(cudaEventCreate(&b),"event");
    launch();
    std::array<float,7> t;
    for(auto& m:t) {
        gpu::check(cudaEventRecord(a),"start");
        for(int i=0;i<10;i++) launch();
        gpu::check(cudaEventRecord(b),"stop");
        gpu::check(cudaEventSynchronize(b),"sync");
        gpu::check(cudaEventElapsedTime(&m,a,b),"time");
    }
    std::sort(t.begin(),t.end());
    std::cout<<name<<" ms="<<t[3]/10<<'\n';
    cudaEventDestroy(a);
    cudaEventDestroy(b);
}
}
int main(int argc,char**) {
    std::cout<<std::setprecision(10)<<std::unitbuf;
    Options o;
    o.grid={8,4,2};
    o.body.origin={.5,.5,.5};
    o.membrane=true;
    o.body.spin=o.body.stretch=o.body.speed=0;
    o.body.heave=.4*h;
    double y=.5-1.e-8*h;
    MovingSurface wall(o,plates(y));
    Topology topology;
    gpu::DeviceArray<int> step(1);
    gpu::DeviceArray<Frame> frame(1);
    constexpr double scale=160./reach;
    double velocity=0.;
    for(int i=0;i<131072;i++) {
        double t=(i+.5)/131072.,z=160*t,d=1.-exp(-z/17.);
        velocity+=reach*(-.3+.9*t)/(1.+.41*z*d*d)/131072.;
    }
    int count=argc>1 ? 65536 : 513;
    gpu::DeviceArray<Layers> bands(count);
    gpu::DeviceArray<double> tau(count);
    for(int time:{0,1,3}) {
        step.upload(&time,1);
        setFrame(o.body,step.data(),.125,frame.data());
        wall.pose(frame.data(),true);
        topology.assign(wall.mesh());
        auto g=topology.view();
        double pos=y+.4*h*sin(2*pi*.125*time);
        auto build=[&]{geometry<<<blocks(count),threads>>>(g,{wall.bvh()},pos,bands.data(),count);};
        build();
        auto v=bands.download();
        require(v[5].status==BandStatus::Overflow,"truncated band");
        require(v[0].status==BandStatus::Blocked,"crossed the opposite sheet");
        require(v[3].status==BandStatus::Outside && v[4].status==BandStatus::Invalid,"bad rays");
        for(int i=1;i<count;i++) {
            if(i==3 || i==4 || i==5) continue;
            require(v[i].status==BandStatus::Valid && v[i].count>=3,"missing layers");
            double a=0;
            for(int j=0;j<v[i].count;j++) {
                require(v[i].end[j]-a>=h/4,"tiny independent fragment");
                a=v[i].end[j];
            }
            closeTo(a,reach,1.e-14,"column extent");
        }
        if(!time) closeTo(v[6].end[0],h*(1.+1.e-8),1.e-14,"first sliver not merged");
        auto run=[&]<Space space,bool matched=false>() {
            auto launch=[&] {solve<space,matched><<<(count+3)/4,128>>>(bands.data(),tau.data(),count,scale,velocity);};
            launch();
            auto a=tau.download();
            require(std::isnan(a[0]) && std::isnan(a[3]) && std::isnan(a[4]),"invalid ray returned flux");
            double err=0;
            for(int i=1;i<count;i++) if(i!=3 && i!=4 && i!=5) {
                require(std::isfinite(a[i]),"invalid normal solve");
                err=std::max(err,std::abs(a[i]+.3));
            }
            if(argc>1 && !time) timeKernel(matched?"matched":space==Space::Q2?"Q2":"enriched",launch);
            return err;
        };
        if(argc>1 && !time) timeKernel("geometry",build);
        double e=run.template operator()<Space::Enriched>(),q=run.template operator()<Space::Q2>();
        double fast=run.template operator()<Space::Enriched,true>();
        require(fast<1.e-7,"matched integral");
        std::cout<<"frame="<<time<<" leaves="<<g.count<<" rays="<<count<<" layers="<<v[6].count
                 <<" matched="<<fast<<" max_error="<<e<<" q2="<<q<<'\n';
        require(e<1.e-7 && e<q,"wrong column shear");
    }
    auto ad=response(Dual(.017,1.));
    double fd=(response(.0170001)-response(.0169999))/2.e-7;
    std::cout<<"interface_derivative="<<ad.d<<" fd="<<fd<<'\n';
    require(std::abs(ad.d)>1.e-6,"trivial derivative");
    closeTo(ad.d,fd,1.e-7,"band tangent");
}
