#include "ring_fixture.cuh"
#include "ring_reference.cuh"
#include "three/sharp/advance.cuh"
#include "check.hpp"
#include <OctreeNeighbors.cuh>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <string_view>

using namespace sharp_test;
namespace {
using namespace sharp_test::reference;
__device__ double squared(Point u) {return dot(u,u);}
__device__ double squared(double x) {return x*x;}

// Independent finite differences of velocity and pressure at interior
// points check the manufactured source before comparing discrete fields.
__global__ void checkSource(Flow data,double* errors) {
    int i=threadIdx.x;
    double t=.021+.00023*i,r=inner+.01+(outer-inner-.02)*(i+.5)/threads;
    Point x{.5+r*cos(2.3*i),.5+r*sin(2.3*i),.23*i};
    auto a=data.exact(x,t);
    constexpr double h=1.e-4;
    Point lap{},source=((data.velocity(x,t+h)-data.velocity(x,t-h))*8.-
                       (data.velocity(x,t+2.*h)-data.velocity(x,t-2.*h)))*(1./(12.*h));
    double div=0.;
    for(int j=0;j<3;j++) {
        Point d{};d[j]=h;
        auto b=data.exact(x+d,t),c=data.exact(x-d,t);
        auto before=data.exact(x-d*2.,t),after=data.exact(x+d*2.,t);
        auto grad=((b.u-c.u)*8.-(after.u-before.u))*(1./(12.*h));
        div+=grad[j];
        lap=lap+((b.u+c.u)*16.-a.u*30.-after.u-before.u)*(1./(12.*h*h));
        source=source+grad*a.u[j];
        source[j]+=((b.p-c.p)*8.-(after.p-before.p))*(1./(12.*h));
    }
    errors[i]=sqrt(squared(source-lap*nu-a.force()))+fabs(div);
}

struct Norms {
    double shear,stress,normal,pressure,p,slope,g,wrong,area,slip;
    __device__ void add(const Norms& a) {
        shear+=a.shear;stress+=a.stress;normal+=a.normal;pressure+=a.pressure;p+=a.p;
        slope+=a.slope;g+=a.g;wrong+=a.wrong;area+=a.area;slip+=a.slip;
    }
};

__global__ void wall(Coupling<double> op,const Field<double>* field,const double* pressure,
                     const double* shift,Flow data,double time,Norms* partial) {
    int face=blockIdx.x,i=threadIdx.x;
    auto& s=op.space;
    auto& m=s.domain;
    auto& f=m.mesh.faces[face];
    if(f.boundary!=Boundary::Lower && f.boundary!=Boundary::Upper) {
        if(!i)partial[face]={};
        return;
    }
    int c=m.group[f.left>=0?f.left:f.right];
    auto& a=s.mass[c].chart;
    auto pivot=a.local(m.groups[c].centre);
    auto slope=curvature(op,c,pressure);
    Norms v{};
    for(int j=0;j<f.tiles;j++) {
        auto q=f.samples[j*weak::nq+i];
        auto x=a.local(q.x);
        auto u=evaluate(field[c],x,a.grad,false);
        auto ref=data.exact(q.x,time);
        auto n=q.normal;
        Point t{-n.y,n.x,0.};
        auto gradient=u.grad.col[0]*n.x+u.grad.col[1]*n.y;
        auto exact=ref.dx*n.x+ref.dy*n.y;
        auto diff=gradient-exact;
        auto p=pressureValue(pressure+c*np,x,slope,pivot)+*shift;
        auto g=pressureGradient(pressure+c*np,x,a.grad,slope,pivot);
        double w=q.weight;
        v.shear+=w*(squared(dot(diff,t))+squared(diff.z));
        v.stress+=w*squared(exact);
        v.normal+=w*squared(dot(gradient,n));
        v.pressure+=w*squared(p-ref.p);
        v.p+=w*squared(ref.p);
        v.slope+=w*squared(dot(g-ref.dp,n));
        v.g+=w*squared(dot(ref.dp,n));
        v.wrong+=w*double(dot(exact,t)*dot(gradient,t)<0.);
        v.area+=w;
        v.slip+=w*squared(u.u);
    }
    __shared__ Norms buf[weak::nq];
    buf[i]=v;
    __syncthreads();
    if(!i) {
        for(int j=1;j<weak::nq;j++)v.add(buf[j]);
        partial[face]=v;
    }
}

__global__ void reduceWall(Mesh<double> m,const Norms* partial,Norms* result) {
    int i=threadIdx.x;
    Norms v{};
    auto type=blockIdx.x?Boundary::Upper:Boundary::Lower;
    for(int j=i;j<m.faceCount;j+=threads)if(m.faces[j].boundary==type)v.add(partial[j]);
    __shared__ Norms buf[threads];
    buf[i]=v;
    __syncthreads();
    if(!i) {
        for(int j=1;j<threads;j++)v.add(buf[j]);
        result[blockIdx.x]=v;
    }
}

// Check the roots of 1-beta*x at z=0.37 separately from the axial
// symmetry zeros. A sign jump across groups is not a resolved root.
struct Crossing {
    int changes,jumps; // negative count indicates a missing or nonfinite sample
    double errorDegrees;
};
static_assert(sizeof(Crossing)==2*sizeof(int)+sizeof(double));

__global__ void crossings(octree::OcTreeDeviceView tree,Space<double> space,
                          const Field<double>* field,Crossing* result) {
    constexpr int intervals=1024;
    int k=blockIdx.x;
    double radius=k<2?inner:outer;
    double alpha=acos(1./(beta*radius));
    double exact=k%2?2.*pi-alpha:alpha;
    double step=pi/(4.*intervals);
    __shared__ double stress[intervals+1];
    __shared__ int group[intervals+1];
    for(int j=threadIdx.x;j<=intervals;j+=blockDim.x) {
        double theta=exact+step*(j-intervals/2);
        double nx=cos(theta),ny=sin(theta);
        Point p{.5+radius*nx,.5+radius*ny,.37};
        auto id=octree::locateLeaf(tree,{p.x,p.y,p.z});
        auto& m=space.domain;
        group[j]=-1;
        if(id>=tree.count)continue;
        int first=m.mesh.leafStart[id],end=m.mesh.leafStart[id+1];
        if(first==end)continue;
        int c=m.group[k<2?first:end-1];
        if(m.groups[c].wall!=(k<2?-1:1))continue;
        auto& a=space.mass[c].chart;
        auto g=evaluate(field[c],a.local(p),a.grad,false).grad;
        auto d=g.col[0]*nx+g.col[1]*ny;
        stress[j]=-ny*d.x+nx*d.y;
        group[j]=c;
    }
    __syncthreads();
    if(threadIdx.x)return;
    Crossing r{};
    for(int j=0;j<=intervals;j++) {
        if(group[j]<0 || !isfinite(stress[j])) {r.changes=-1;break;}
        if(!j || (stress[j-1]>0.)==(stress[j]>0.))continue;
        ++r.changes;
        if(group[j-1]!=group[j]) {++r.jumps;continue;}
        double fraction=stress[j-1]/(stress[j-1]-stress[j]);
        r.errorDegrees=step*(j-1-intervals/2+fraction)*180./pi;
    }
    result[k]=r;
}

Norms run(int n,int steps,double dt,double axial,bool rotating,Penalty method,double thickness=.16,double support=.4) {
    Flow data{axial};
    double h=thickness/n;
    int z=axial?std::max(2,n/2):2;
    RingSpace<double> grid(n,2,.5,.5,{inner,inner+h,inner+3*h,outer-3*h,outer-h,outer},true,z,support,rotating);
    auto s=grid.s;
    auto& m=s.domain;
    arborflow::three::sharp::Gradient<double> grad;
    auto op=grad.build(s,true);
    Advance<double> flow(op,{nu,0.,Diffusion::Laplace,method});
    flow.enablePressurePrediction();
    flow.initialize(data,0.);
    Loads<double> loads;
    gpu::DeviceArray<Field<double>> field(m.count);
    gpu::DeviceArray<Norms> partial(m.mesh.faceCount),result(2);
    gpu::DeviceArray<Crossing> roots(4);
    double ms=0.;
    Norms a{};
    for(int it:{0,steps}) {
        if(it) {
            using Clock=std::chrono::steady_clock;
            auto t0=Clock::now();
            for(int i=0;i<steps;i++)flow.step(data,i*dt,dt);
            gpu::check(cudaDeviceSynchronize(),"ring vortex steps");
            ms=std::chrono::duration<double,std::milli>(Clock::now()-t0).count()/steps;
        }
        auto p=flow.pressure(data,it*dt,&loads);
        reconstruct(s,flow.velocity(),field.data());
        wall<<<m.mesh.faceCount,weak::nq>>>(op,field.data(),p,loads.pressureShift(),data,it*dt,partial.data());
        reduceWall<<<2,threads>>>(m.mesh,partial.data(),result.data());
        crossings<<<4,threads>>>(grid.channel.tree.deviceView(),s,field.data(),roots.data());
        gpu::check(cudaGetLastError(),"sample cylinder shear");
        auto norms=result.download();
        auto angles=roots.download();
        for(int j=0;j<2;j++) {
            auto v=norms[j];
            std::cout<<"n="<<n<<" z="<<z<<" axial="<<axial<<" frame="<<rotating
                     <<" trace="<<(method==Penalty::Trace)<<" groups="<<m.count
                     <<" steps="<<it<<" t="<<it*dt<<" side="<<j
                     <<" shear="<<sqrt(v.shear/v.stress)<<" normal="<<sqrt(v.normal/v.stress)
                     <<" p="<<sqrt(v.pressure/v.p)<<" dpdn="<<sqrt(v.slope/v.g)
                     <<" sign="<<v.wrong/v.area<<" slip="<<sqrt(v.slip/v.area);
            for(int h=0;h<2;h++) {
                auto r=angles[2*j+h];
                require(r.changes>=0,"missing or nonfinite angular sample");
                if(n==24 && it==160)
                    require(r.changes==1 && !r.jumps && std::abs(r.errorDegrees)<1.,
                            "unresolved or inaccurate fine-grid shear reversal");
                std::cout<<(h?" lower_deg=":" upper_deg=");
                if(r.changes==1 && !r.jumps)std::cout<<r.errorDegrees;
                else std::cout<<"unresolved("<<r.changes<<","<<r.jumps<<")";
            }
            std::cout<<" ms_step="<<ms<<'\n';
            closeTo(v.area,2.*pi*(j?outer:inner),1.e-10,"annular surface coverage");
            require(std::isfinite(v.shear+v.normal+v.pressure+v.slope) && v.slip<1.e-20,"invalid trace");
            if(rotating)require(v.normal<1.e-20*v.stress,"wall normal derivative");
        }
        a=norms[0];
    }
    return a;
}
}
int main(int argc,char** argv) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    gpu::DeviceArray<double> errors(threads);
    for(double axial:{0.,1.}) {
        checkSource<<<1,threads>>>(Flow{axial},errors.data());
        double max=0.;
        for(auto e:errors.download()) {
            require(std::isfinite(e),"manufactured source");
            max=std::max(max,e);
        }
        std::cout<<"axial="<<axial<<" source_fd="<<max<<'\n';
        require(max<1.e-8,"incorrect source");
    }
    if(argc==1) {
        for(bool rotating:{false,true})for(auto method:{Penalty::Area,Penalty::Trace}) {
            auto v=run(8,4,.000025,1.,rotating,method);
            require(v.shear<.04*.04*v.stress && v.normal<.1*.1*v.stress && v.wrong<.025*v.area &&
                    v.pressure<.04*.04*v.p && v.slope<.2*.2*v.g,"coarse vortex wall resolution");
        }
        return 0;
    }
    auto method=Penalty::Area;
    if(std::string_view(argv[argc-1])=="trace") {
        method=Penalty::Trace;
        --argc;
    }
    if(std::string_view(argv[1])=="offset") {
        require(argc==2,"use offset [trace]");
        for(int n:{10,14,20})for(bool frame:{false,true})
            run(n,40,.000025,1.,frame,method,.19,.45);
        return 0;
    }
    bool full=std::string_view(argv[1])=="full";
    require((full || std::string_view(argv[1])=="sweep") &&
            (argc==2 || (argc==3 && std::string_view(argv[2])=="frame")),"use sweep or full [frame] [trace]");
    for(double axial:{0.,1.}) {
        Norms first{};
        for(int n:{8,12,16,24}) {
            auto v=run(n,full?160:16,.000025,axial,argc>2,method);
            if(n==8)first=v;
            if(n==24)require(v.shear<.005*.005*v.stress && v.normal<.01*.01*v.stress &&
                             v.pressure<.002*.002*v.p && v.slope<.015*.015*v.g &&
                             v.shear<.05*first.shear && v.slope<.05*first.slope,"inner wall refinement");
        }
    }
}
