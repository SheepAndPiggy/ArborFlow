#include "three/forest.cuh"
#include "three/ibm.cuh"
#include "three/sample.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>

using namespace diffibm::three;
using diffibm::Dual;
namespace {
constexpr double radius=0.125;
__global__ void polynomial(Grid g,Tangent* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    auto x=g.cells[k/27].node(k%27)-Point{.375,.5,.5};
    Dual r{radius,1};
    u[k]={0,0,dot(x,x)-r*r};
}
__global__ void checkProfile(Grid g,int n,const Tangent* u,double* error) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count) return;
    auto cell=g.cells[k];
    Point x=cell.lo+Point{.77,.33,.56}*cell.h;
    if(x.x<.2 || x.x>.8 || x.y<.2 || x.y>.8 || x.z<.2 || x.z>.8) {
        error[k]=0;
        return;
    }
    bool valid=true;
    Tangent target{{x.x,1},x.y,x.z};
    auto j=interpolate<Dual>(g,n,u,target,nullptr,valid);
    auto p=x-Point{.375,.5,.5};
    error[k]=fabs(j.z.v-(dot(p,p)-radius*radius))+fabs(j.z.d-(2*p.x-2*radius));
}
// Compare the original one-thread interpolation with every lane of a
// group, including partial stencils, seams and a non-multiple grid tail.
__global__ void checkSamples(Grid g,const Tangent* u,const Dual* support,double* err) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    int c=id/8;
    if(c>=g.count) return;
    auto cell=g.cells[c];
    auto p=cell.lo+Point{.92,.28,.64}*cell.h;
    Tangent x{{c%5 ? p.x : -.003,1.},{p.y,.2},{c%7 ? p.z : 1.001,-.7}};
    bool a=true,b=true;
    auto ref=interpolate<Dual>(g,32,u,x,support,a);
    auto grouped=interpolate<Dual,true>(g,32,u,x,support,b);
    double d=a==b ? 0 : 1;
    for(int j=0;j<3;j++) {
        d+=fabs(ref[j].v-grouped[j].v)/(1+fabs(ref[j].v));
        d+=fabs(ref[j].d-grouped[j].d)/(1+fabs(ref[j].d));
    }
    err[id]=d;
}
__global__ void slab(Grid g,double half,double h,Boundary<Dual>* band) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    double x=g.cells[k/nodes].node(k%nodes).x-.09375;
    x-=nearbyint(x);
    Boundary<Dual> b{};
    b.normal.x=x<0 ? -1 : 1;
    band[k]=moments(b,Dual(fabs(x)-half),h);
}
__global__ void checkDepth(Grid g,double eps,const Boundary<Dual>* band,double* result) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<g.count*nodes) result[k]=inwardWeight(g,band,eps,k);
}
}
int main() {
    Forest forest({8,3,2});
    Body body;
    body.radius={radius,1};
    body.stretch=body.heave=body.speed=body.spin=0;
    gpu::DeviceArray<Frame> frame(1);
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    setFrame(body,step.data(),1,frame.data());
    forest.update(frame.data());
    Topology mesh;
    mesh.assign(forest.mesh());
    auto g=mesh.view();
    int count=g.count*nodes;
    constexpr double h=1./32;
    gpu::DeviceArray<Boundary<Dual>> band(count);
    gpu::DeviceArray<Tangent> u(count),dst(count);
    gpu::DeviceArray<WallSample<Dual>> stress(count);
    gpu::DeviceArray<double> errors(g.count);
    gpu::DeviceArray<Dual> support(g.count);
    measure(g,frame.data(),h,band.data());
    fluidSupport(g,h,band.data(),support.data());
    polynomial<<<blocks(count),threads>>>(g,u.data());
    checkProfile<<<blocks(g.count),threads>>>(g,32,u.data(),errors.data());
    shear(g,h,32,band.data(),support.data(),u.data(),Dual(1),stress.data());
    immerse(g,band.data(),u.data(),dst.data());
    recover(g,h,32,band.data(),support.data(),dst.data(),u.data());
    auto wall=band.download();
    auto field=u.download();
    auto samples=stress.download();
    int near=0,valid=0,exact=0;
    double worst=0, worstTangent=0;
    for(auto e:errors.download()) closeTo(e,0,1e-11,"octree interpolation Q2 tangent");
    for(int k=0;k<count;k++) {
        const auto& b=wall[k];
        require(b.mu0.v>=0 && b.mu0.v<=1 && b.mu1.v>=0,"nonnegative BDIM moments");
        if(std::abs(b.distance.v)>=h) continue;
        closeTo(b.mu0.d,-0.5*(1+cos(pi*b.distance.v/h))/h,1e-11,"mask derivative");
        closeTo(b.mu1.d,-b.distance.v*b.mu0.d,1e-11,"first moment derivative");
        near++;
        closeTo(b.distance.d,-1,1e-12,"sphere distance derivative");
        if(std::abs(b.distance.v)<1e-14) {
            closeTo(b.mu0.v,0.5,1e-13,"BDIM at surface");
            closeTo(b.mu1.v,h*(0.25-1/(pi*pi)),1e-13,"BDIM first moment");
            closeTo(b.mu0.d,-1/h,1e-11,"BDIM mask derivative");
        }
        auto s=samples[k];
        if(!s.valid) continue;
        valid++;
        double dot=0;
        for(int i=0;i<3;i++) dot+=field[k][i].v*b.normal[i].v;
        for(int i=0;i<3;i++) {
            double e=double(i==2)-b.normal[i].v*b.normal.z.v;
            double err=std::abs(s.shear[i].v-2*radius*e);
            double errT=std::abs(s.shear[i].d-2*e);
            require(err<1e-10 && errT<1e-9,"sphere shear reconstruction");
            worst=std::max(worst,err);
            worstTangent=std::max(worstTangent,errT);
            double center=i==0 ? .375 : .5;
            closeTo(s.foot[i].v,center+radius*b.normal[i].v,1e-12,"sphere foot");
            if(std::abs(b.distance.v)<1e-14) {
                closeTo(field[k][i].v-dot*b.normal[i].v,0,1e-11,"tangential no-slip");
                closeTo(field[k][i].v,b.wall[i].v,1e-11,"wall value including no penetration");
                exact++;
            }
        }
    }
    std::cout<<std::setprecision(10)<<"sphere leaves="<<g.count<<" band="<<near
             <<" probes="<<valid<<" wall_nodes="<<exact/3<<" shear_max="<<worst
             <<" tangent_max="<<worstTangent<<'\n';
    require(valid==near && valid>0 && exact>0,"insufficient sphere probe coverage");
    // Re-evaluate the identical layout through the shared geometry path.
    // Random DG traces at a coincident position must remain distinct.
    Topology shared;
    shared.assign(forest.mesh(),true);
    auto compressed=shared.view();
    require(compressed.locations>0 && compressed.locations<count/2,"geometry sharing ratio");
    gpu::DeviceArray<Tangent> separate(count),cached(count);
    for(int k=0;k<count;k++) {
        field[k].x={sin(2.*k),cos(3.*k)};
        field[k].y={sin(5.*k),cos(7.*k)};
        field[k].z={sin(11.*k),cos(13.*k)};
    }
    u.upload(field);
    errors.resizeDiscard(8*g.count);
    checkSamples<<<blocks(8*g.count),threads>>>(g,u.data(),support.data(),errors.data());
    auto gaps=errors.download();
    for(auto e:gaps) closeTo(e,0,1e-10,"parallel interpolation and tangent");
    std::cout<<"grouped_sample_error="<<*std::max_element(gaps.begin(),gaps.end())<<'\n';
    recover(g,h,32,band.data(),support.data(),u.data(),separate.data());
    measure(compressed,frame.data(),h,band.data());
    fluidSupport(compressed,h,band.data(),support.data());
    recover(compressed,h,32,band.data(),support.data(),u.data(),cached.data());
    auto materialized=band.download();
    auto x=separate.download(),y=cached.download();
    for(int k=0;k<count;k++) {
        closeTo(materialized[k].mu0.v,wall[k].mu0.v,1e-12,"shared fraction");
        closeTo(materialized[k].mu0.d,wall[k].mu0.d,1e-10,"shared fraction derivative");
        for(int a=0;a<3;a++) {
            closeTo(x[k][a].v,y[k][a].v,1e-11,"shared reconstruction");
            closeTo(x[k][a].d,y[k][a].d,1e-10,"shared tangent");
        }
    }
    std::cout<<"trace_nodes="<<count<<" sample_locations="<<compressed.locations<<'\n';
    support.fillBytes(0);
    shear(g,h,32,band.data(),support.data(),dst.data(),Dual(1),stress.data());
    for(auto s:stress.download()) require(!s.valid,"blocked probe must not return stress");
    errors.resizeDiscard(count);
    // Thick periodic slab straddles x=0. No point of the thin slab
    // is one kernel width inside the wall, irrespective of alignment.
    for(double half:{.125,.25*h}) {
        slab<<<blocks(count),threads>>>(g,half,h,band.data());
        checkDepth<<<blocks(count),threads>>>(g,h,band.data(),errors.data());
        int active=0,missing=0;
        for(auto m:errors.download()) {
            require(m==-1 || (m>=0 && m<=1),"invalid inward weight");
            if(m>=0) { ++active; missing+=m>0; }
        }
        std::cout<<"slab_half="<<half<<" samples="<<active<<" positive="<<missing<<'\n';
        require(active>0 && (half>h ? missing==0 : missing==active),"solid sample at offset");
    }
}
