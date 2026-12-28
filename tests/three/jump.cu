#include "three/forest.cuh"
#include "three/projection.cuh"
#include "check.hpp"
#include <cub/block/block_reduce.cuh>
#include <iomanip>

using namespace arborflow::three;
namespace {
// An infinite plane normal to the integer vector k has a single spatially
// constant pressure-impulse jump J. The periodic fluid length is 1/|k|.
struct Sheet {
    Point k;
    double intercept,length,eps;
    __device__ double distance(Point x) const {
        double s=dot(k,x)-intercept;
        return (s-nearbyint(s))*length;
    }
};

// Use a trilinear DG projection of the signed Heaviside indicator with
// the same regularization as the velocity kernel. Continue from the cell
// centre so a remote wrap of the signed coordinate cannot cut this cell.
__global__ void indicator(Grid g,Sheet wall,Pressure* step,double* w) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    auto cell=g.cells[c];
    auto mid=cell.node(13);
    double d=wall.distance(mid);
    Pressure p{};
    for(int j=0;j<nodes;j++) {
        auto x=cell.node(j);
        double s=d+dot(wall.k,x-mid)*wall.length;
        double H=moments(Boundary<double>{},s,wall.eps).mu0;
        w[nodes*c+j]=moments(Boundary<double>{},fabs(s),wall.eps).mu0;
        for(int i=0;i<8;i++) {
            double a=mass(j)*H;
            for(int t=0;t<3;t++) if((i>>t)&1) a*=rt3*(coordinate(j,t)-1);
            p.v[i]+=a;
        }
    }
    step[c]=p;
}
__global__ void lifting(Grid g,Sheet wall,const Pressure* step,Point* lift) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nodes*g.count) return;
    int c=i/nodes;
    // Discard the fictitious jump half a period from the physical plane.
    lift[i]=fabs(wall.distance(g.cells[c].node(13)))<.25*wall.length
             ? gradient(g,step,c,i%nodes) : Point{};
}

struct Measurement {
    double p[2],volume[2],velocity,transport,weak,unit;
    __device__ Measurement operator+(const Measurement& b) const {
        return {{p[0]+b.p[0],p[1]+b.p[1]},{volume[0]+b.volume[0],volume[1]+b.volume[1]},
                fmax(velocity,b.velocity),fmax(transport,b.transport),weak+b.weak,unit+b.unit};
    }
};
struct Trial {
    double jump,next;
    Measurement probe;
};

// Add w J G H to the predictor. The same predictor is used to assemble
// the Poisson RHS and to correct the velocity. No post-hoc velocity fix.
__global__ void predict(int n,Sheet wall,const double* w,const Point* lift,Point* u,const Trial* stage) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) u[i]=wall.k*((1-w[i])*wall.length)+lift[i]*(w[i]*stage->jump);
}
__global__ void measure(Grid g,Sheet wall,const Pressure* q,const Point* u,
                        const Point* m,const Point* lift,Measurement* out) {
    using Sum=cub::BlockReduce<Measurement,threads>;
    __shared__ typename Sum::TempStorage temp;
    int c=blockIdx.x*threads+threadIdx.x;
    Measurement a{};
    if(c<g.count) {
        auto cell=g.cells[c];
        double s=wall.distance(cell.node(13)),h=cell.h,vol=h*h*h;
        auto normal=wall.k*wall.length;
        double reach=.5*h*(fabs(normal.x)+fabs(normal.y)+fabs(normal.z));
        // One-sided extrapolation from unmasked cells not intersecting a
        // signed coordinate seam. Do not use the analytic normal slope.
        if(fabs(s)>wall.eps+reach && fabs(s)+reach<.5*wall.length) {
            double slope=0;
            for(int d=0;d<3;d++) slope+=normal[d]*q[c].v[1<<d]*(2*rt3/h);
            a.p[s>0]=vol*(q[c].v[0]-s*slope);
            a.volume[s>0]=vol;
        }
        for(int j=0;j<nodes;j++) {
            int k=nodes*c+j;
            auto v=u[k]-normal,r=m[k]-normal;
            a.velocity=fmax(a.velocity,sqrt(dot(v,v)));
            a.transport=fmax(a.transport,sqrt(dot(r,r)));
            a.unit+=vol*mass(j)*dot(lift[k],normal)*wall.length;
        }
        auto residual=divergence(g,u,c);
        for(double v:residual.v) a.weak+=v*v/vol;
    }
    auto result=Sum(temp).Sum(a);
    if(!threadIdx.x) out[blockIdx.x]=result;
}

// For this translation-invariant problem the trace update F(J) is affine
// with only one unknown. Eliminate the scalar residual J-F(J) by secant.
__global__ void feedback(const Measurement* partial,int n,Trial* rows,int i,double reference) {
    using Sum=cub::BlockReduce<Measurement,threads>;
    __shared__ typename Sum::TempStorage temp;
    Measurement local{};
    for(int j=threadIdx.x;j<n;j+=threads) local=local+partial[j];
    auto a=Sum(temp).Sum(local);
    if(threadIdx.x) return;
    double j=a.p[1]/a.volume[1]-a.p[0]/a.volume[0];
    rows[i].next=j;
    rows[i].probe=a;
    if(i==0) rows[1].jump=j;
    if(i==1) {
        double f0=rows[0].next;
        double denom=2*f0-j;
        rows[2].jump=fabs(denom)>1.e-15 ? f0*f0/denom : NAN;
    }
    // Separate oracle control, never used in the first three solves.
    if(i==2) rows[3].jump=reference;
}

void run(int roots,int X,int Z,double phase) {
    int n=4*roots;
    Sheet wall{{double(X),1,double(Z)},.5+phase/n,1/std::sqrt(1.+X*X+Z*Z),.5/n};
    mesh::Geometry patch;
    for(int i=0;i<=X+Z;i++) {
        unsigned v=patch.positions.size();
        for(int j=0;j<4;j++) {
            double x=j%2,z=j/2;
            patch.positions.push_back({x,wall.intercept+i-X*x-Z*z,z});
        }
        patch.triangles.push_back({v,v+1,v+2});
        patch.triangles.push_back({v+1,v+3,v+2});
    }
    surface::SurfaceData mesh;
    mesh.build(patch,{},false);
    Forest tree({roots,3,3});
    tree.update(mesh.view());
    Topology topology;
    topology.assign(tree.mesh());
    auto g=topology.view();
    require(g.mortarCount>0,"jump test needs nonconforming faces");
    gpu::DeviceArray<Pressure> H(g.count);
    gpu::DeviceArray<double> w(nodes*g.count);
    gpu::DeviceArray<Point> u(nodes*g.count),flux(nodes*g.count),lift(nodes*g.count);
    gpu::DeviceArray<Trial> stages(4);
    stages.fillBytes(0);
    int nb=blocks(g.count);
    gpu::DeviceArray<Measurement> partial(nb);
    indicator<<<nb,threads>>>(g,wall,H.data(),w.data());
    lifting<<<blocks(g.count*nodes),threads>>>(g,wall,H.data(),lift.data());
    // A pressure impulse O(1) across width h has an O(h^-3/2)
    // divergence RHS in L2. Control the absolute error of the projected
    // velocity by tightening the *linear* solve for this test only.
    PressureOptions options;
    options.tolerance=1.e-13;
    Projection projection(options);
    projection.prepare(g,w.data());
    for(int i=0;i<4;i++) {
        predict<<<blocks(g.count*nodes),threads>>>(g.count*nodes,wall,w.data(),lift.data(),u.data(),stages.data()+i);
        projection.project(u.data());
        reconstructFlux(g,u.data(),flux.data());
        measure<<<nb,threads>>>(g,wall,projection.impulse(),u.data(),flux.data(),lift.data(),partial.data());
        feedback<<<1,threads>>>(partial.data(),nb,stages.data(),i,wall.length);
    }
    auto r=stages.download();
    SolveStats stats{};
    gpu::check(cudaMemcpy(&stats,projection.stats(),sizeof(stats),cudaMemcpyDeviceToHost),"jump statistics");
    std::cout<<"n="<<n<<" plane="<<X<<1<<Z<<" phase="<<phase<<" leaves="<<g.count<<" it="<<stats.iterations
             <<" unit="<<r[0].probe.unit<<" base="<<r[0].probe.transport<<" explicit="<<r[1].probe.transport
             <<" secant="<<r[2].probe.transport<<" field="<<r[2].probe.velocity
             <<" jump_rel="<<fabs(r[2].jump/wall.length-1)<<" weak="<<sqrt(r[2].probe.weak)
             <<" oracle="<<r[3].probe.transport<<std::endl;
    require(stats.calls==4 && !stats.failures,"pressure iterations");
    closeTo(r[0].probe.unit,1.,1.e-11,"jump partition of unity");
    require(r[0].probe.transport>.1,"sensitive zero-thickness control");
    for(auto a:r)
        require(a.probe.volume[0]>0 && a.probe.volume[1]>0 && sqrt(a.probe.weak)<1.e-7 &&
                std::isfinite(a.next+a.probe.velocity+a.probe.transport),"finite pressure jump and divergence");
    require(r[3].probe.transport<1.e-8 && r[3].probe.velocity<1.e-8,"known pressure jump");
    require(r[2].probe.transport<1.e-7 && r[2].probe.velocity<1.e-7 &&
            fabs(r[2].jump/wall.length-1)<1.e-7,"pressure jump feedback");
}
}
int main(int argc,char** argv) try {
    std::cout<<std::setprecision(12);
    int roots=argc>1 ? std::stoi(argv[1]) : 8;
    require(roots>=8 && roots<=32,"jump roots 8..32");
    for(double phase:{0.,.125,.25,.375,.5}) {
        run(roots,0,0,phase);
        run(roots,1,0,phase);
        run(roots,1,1,phase);
        run(roots,2,0,phase);
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
