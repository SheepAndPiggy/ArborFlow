#include "sharp/cylinder.cuh"
#include "check.hpp"
#include <OctreeNeighbors.cuh>
#include <algorithm>
#include <iomanip>

using namespace cylinder;
namespace {
constexpr double width=.18*.18-radius*radius,omega=12.;

// Steady divergence-free swirl u=F(r^2)(-Y,X,0) confined inside r=.18.
// Thus both velocity and traction vanish at the exit. A separate
// hydrostatic experiment uses p=.05(x-L)(x-cx), zero at that exit.
struct Manufactured {
    double nu;
    bool hydro;
    __device__ Point velocity(Point x,double) const {
        double a=x.x-cx,b=x.y-cy,t=(a*a+b*b-radius*radius)/width;
        if(hydro || t>=1.)return {};
        double z=1.-t;
        return Point{-b,a,0.}*(omega*t*z*z*z*z);
    }
    __device__ Point rate(Point,double) const {return {};}
    __device__ Point force(Point x,double) const {
        if(hydro)return {.05*(2.*x.x-length-cx),0.,0.};
        double a=x.x-cx,b=x.y-cy,s=a*a+b*b,t=(s-radius*radius)/width;
        if(t>=1.)return {};
        double z=1.-t;
        double f=omega*t*z*z*z*z,df=omega*z*z*z*(1.-5.*t)/width;
        double ddf=omega*z*z*(20.*t-8.)/(width*width);
        return Point{a,b,0.}*(-f*f)-Point{-b,a,0.}*(nu*(8.*df+4.*s*ddf));
    }
};

struct Trace {
    int group,members;
    double p,slope;
};

__device__ Point site() {
    double y=13.*height/24.,dy=y-cy;
    return {cx-sqrt(radius*radius-dy*dy),y,.037};
}

// The functional is p_b(x)-p_a(x). Assemble it in the extended
// pressure space, then pull it back with exactly the recovery transpose.
__global__ void functional(Coupling<double> op,int a,int b,double* out) {
    if(a==b)return;
    int c=threadIdx.x?b:a;
    auto& chart=op.space.mass[c].chart;
    auto x=chart.local(site()),m=chart.local(op.space.domain.groups[c].centre);
    double sign=threadIdx.x?1.:-1.;
    auto v=out+c*op.width();
    for(int j=0;j<np;j++)
        v[j]=sign*(j&1?x.x:1.)*(j&2?x.y:1.)*(j&4?x.z:1.);
    if(op.square)for(int j=0;j<3;j++)v[np+j]=sign*x[j]*(x[j]-2.*m[j]);
}

// Independent face quadrature for the dual work of the jump term.
// Split by incidence with the two target groups, not Euclidean distance.
__global__ void work(Space<double> s,const Field<double>* u,const Field<double>* dual,
                     int a,int b,Point* parts,const TraceBound<double>* bounds) {
    auto& m=s.domain;
    int i=blockIdx.x,k=threadIdx.x;
    auto& f=m.mesh.faces[i];
    bool flip=f.left<0;
    int c=m.group[flip?f.right:f.left],r=m.other(c,flip?-i-1:i+1);
    if(r==-2 || (f.boundary!=Boundary::Interior && f.boundary!=Boundary::Box)) {
        if(!k)parts[i]={};
        return;
    }
    double eta=r<0?u[c].penalty:fmax(u[c].penalty,u[r].penalty);
    double v=0.;
    for(int j=0;j<f.tiles;j++) {
        auto q=f.samples[weak::nq*j+k];
        if(bounds) {
            auto local=[&](int g) {
                if(q.normal[m.mesh.axis]!=0.)return bounds[g].axial;
                auto v=s.mass[g].chart.grad.project(q.normal);
                if(s.mass[g].wall)v.z*=2.;
                return bounds[g].transverse*sqrt(dot(v,v));
            };
            eta=r<0?4.*local(c):local(c)+local(r);
        }
        auto difference=[&](const Field<double>* field) {
            auto& p=s.mass[c].chart;
            auto left=evaluate(field[c],p.local(flip?q.x-f.shift:q.x),p.grad,false).u;
            if(r<0)return left; // compact support, homogeneous box data
            auto& t=s.mass[r].chart;
            return left-evaluate(field[r],t.local(q.x-f.shift),t.grad,false).u;
        };
        v-=viscosity*eta*q.weight*dot(difference(u),difference(dual));
    }
    __shared__ double sum[weak::nq];
    sum[k]=v;
    __syncthreads();
    if(!k) {
        double total=0.;
        for(double x:sum)total+=x;
        int incidence=int(c==a || c==b)+int(r==a || r==b);
        Point out{};
        out[2-incidence]=total;
        parts[i]=out;
    }
}

__global__ void totals(int n,Point* parts) {
    __shared__ Point sum[threads];
    int k=threadIdx.x;
    Point v{};
    for(int i=k;i<n;i+=threads)v=v+parts[i];
    sum[k]=v;
    for(int i=threads/2;i;i/=2) {
        __syncthreads();
        if(k<i)sum[k]=sum[k]+sum[k+i];
    }
    if(!k)*parts=sum[0];
}

Point attribute(Coupling<double> op,Projection<double>& solver,const Field<double>* field,
                int a,int b,const TraceBound<double>* bounds) {
    int n=op.space.domain.count,f=op.space.domain.mesh.faceCount;
    gpu::DeviceArray<double> test(n*op.width()),rhs(np*n);
    test.fillBytes(0);
    functional<<<1,2>>>(op,a,b,test.data());
    if(op.square)restrictPressure(op,test.data(),rhs.data());
    gpu::DeviceArray<Point> weights(n*nodes),parts(f);
    weights.fillBytes(0);
    // Projecting zero with target d gives +K (K^T K)^-1 d.
    solver.project(weights.data(),op.square?rhs.data():test.data(),1.e-12,1.e-12,4096);
    gpu::DeviceArray<Field<double>> dual(n);
    reconstruct(op.space,weights.data(),dual.data());
    work<<<f,weak::nq>>>(op.space,field,dual.data(),a,b,parts.data(),bounds);
    totals<<<1,threads>>>(f,parts.data());
    gpu::check(cudaGetLastError(),"dual pressure-jump work");
    Point total{};
    gpu::check(cudaMemcpy(&total,parts.data(),sizeof(total),cudaMemcpyDeviceToHost),"read dual work");
    return total;
}

__global__ void omitPenalty(int n,Field<double>* field) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)field[i].penalty=0.;
}

__global__ void subtract(int n,Point* a,const Point* b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)a[i]=a[i]-b[i];
}

// The pressure map is linear on this fixed mesh and the prescribed
// velocity rate is zero. Isolate the SIP jump contribution by subtracting
// two surface assemblies of the same state. Never advance an unpenalized
// state or change the production wall operator.
void penaltyRate(Coupling<double> op,Field<double>* field,Point* out,const TraceBound<double>* bounds) {
    auto s=op.space;
    int n=s.domain.count,faces=s.domain.mesh.faceCount;
    gpu::DeviceArray<weak::Moments<double>> rows(2*faces);
    gpu::DeviceArray<Exchange<double>> flux(faces);
    gpu::DeviceArray<Point> other(n*nodes);
    gpu::DeviceArray<double> bc(n*op.width());
    auto assemble=[&](Point* dst,const TraceBound<double>* scales) {
        rows.fillBytes(0);
        weak::surface<false,true><<<faces,weak::nq,weak::nq*sizeof(weak::Term<double>)>>>(
            s,field,Transport<double>{viscosity,0.,Diffusion::Laplace},Manufactured{viscosity,false},
            0.,0.,rows.data(),flux.data(),scales);
        weak::collect<<<n,32,32*sizeof(Point)>>>(s,rows.data(),dst,bc.data(),op.width());
    };
    assemble(out,bounds);
    omitPenalty<<<blocks(n),threads>>>(n,field);
    assemble(other.data(),nullptr);
    subtract<<<blocks(n*nodes),threads>>>(n*nodes,out,other.data());
    gpu::check(cudaGetLastError(),"isolate penalty residual");
}

// y=13 H/24 is the leaf interface between 153.5 and 154 degrees
// on the rows=6, levels=2 grid. Only ownership is probed on each
// side. Evaluate both polynomials at exactly the same physical point.
__global__ void sample(octree::OcTreeDeviceView tree,Coupling<double> op,
                       const Field<double>* field,const double* pressure,Trace* out) {
    int k=threadIdx.x;
    auto x=site();
    double ny=(x.y-cy)/radius,nx=(x.x-cx)/radius;
    auto leaf=octree::locateLeaf(tree,{x.x,x.y+(k?-1.:1.)*1.e-12,x.z});
    auto& s=op.space;
    auto& m=s.domain;
    out[k]={-1,0,0.,0.};
    if(leaf>=tree.count)return;
    int j=m.mesh.leafStart[leaf];
    if(j>=m.mesh.leafStart[leaf+1] || m.mesh.cells[j].layer!=0)return;
    int c=m.group[j];
    if(m.groups[c].wall!=-1)return;
    auto& a=s.mass[c].chart;
    auto xi=a.local(x);
    auto grad=evaluate(field[c],xi,a.grad,false).grad;
    Point v=grad.col[0]*nx+grad.col[1]*ny;
    double p=pressure?pressureValue(pressure+np*c,xi,curvature(op,c,pressure),
                                    a.local(m.groups[c].centre)):0.;
    out[k]={c,m.groups[c].count,p,v.y*nx-v.x*ny};
}

double check(int rows,double support,bool frame,bool recover,Penalty method=Penalty::Area) {
    double h=rows==6?.007:.005;
    Domain<double> grid(rows,2,{radius,radius+h,radius+2.*h,3.},support,recover,frame);
    auto op=grid.op;
    int count=op.space.domain.count;
    gpu::DeviceArray<Field<double>> field(count);
    gpu::DeviceArray<Trace> pair(2);
    auto read=[&](const Point* u,const double* p) {
        reconstruct(op.space,u,field.data());
        sample<<<1,2>>>(grid.tree.deviceView(),op,field.data(),p,pair.data());
        gpu::check(cudaGetLastError(),"wall interface sample");
        auto v=pair.download();
        for(auto a:v)require(a.group>=0 && std::isfinite(a.slope+a.p),"missing wall trace");
        return v;
    };
    auto solve=[&](Manufactured data) {
        Advance<double> flow(op,{data.nu,0.,Diffusion::Laplace,method});
        flow.initialize(data,0.);
        auto p=flow.pressure(data,0.);
        return read(flow.velocity(),p);
    };
    auto hydro=solve({viscosity,true});
    double y=13.*height/24.-cy,x=cx-std::sqrt(radius*radius-y*y);
    double exact=.05*(x-length)*(x-cx);
    double error=std::max(std::abs(hydro[0].p-exact),std::abs(hydro[1].p-exact));
    if(recover)require(error<1.e-8,"quadratic pressure balance");
    gpu::DeviceArray<Point> u(count*nodes);
    Momentum<double> init(op);
    init.initialize(u.data(),Manufactured{viscosity,false},0.);
    auto raw=read(u.data(),nullptr);
    auto inviscid=solve({0.,false}),viscous=solve({viscosity,false});
    // read() left the projected viscous state in field.
    Projection<double> projection(op,true);
    gpu::DeviceArray<TraceBound<double>> bounds;
    if(method==Penalty::Trace) {
        bounds.resizeDiscard(count);
        traceBounds(op.space,bounds.data());
    }
    auto parts=attribute(op,projection,field.data(),raw[0].group,raw[1].group,bounds.data());
    penaltyRate(op,field.data(),u.data(),bounds.data());
    projection.project(u.data(),nullptr,1.e-11,1.e-12,4096);
    sample<<<1,2>>>(grid.tree.deviceView(),op,field.data(),projection.impulse(),pair.data());
    auto penalty=pair.download();
    auto jump=[](const auto& t){return t[1].p-t[0].p;};
    auto shear=[](const auto& t){return (t[1].slope-t[0].slope)*width/(2.*omega*radius*radius);};
    double consistent=jump(viscous)-jump(inviscid)-jump(penalty);
    require(std::isfinite(consistent),"nonfinite pressure decomposition");
    double closure=parts.x+parts.y+parts.z-jump(penalty);
    std::cout<<"rows="<<rows<<" support="<<support<<" frame="<<frame<<" recovery="<<recover
             <<" groups="<<count<<" ids="<<raw[0].group<<','<<raw[1].group
             <<" members="<<raw[0].members<<','<<raw[1].members
             <<" hydro_error="<<error<<" raw_shear_jump="<<shear(raw)
             <<" projected_shear_jump="<<shear(viscous)<<" inviscid_dp="<<jump(inviscid)
             <<" penalty_dp="<<jump(penalty)<<" other_viscous_dp="<<consistent
             <<" net_dp="<<jump(viscous)<<" shared="<<parts.x<<" adjacent="<<parts.y
             <<" distant="<<parts.z<<" closure="<<closure<<" trace="<<(method==Penalty::Trace)<<'\n';
    require(std::abs(closure)<1.e-10,"dual work differs from direct penalty subtraction");
    if(rows==8)require(raw[0].group==raw[1].group && jump(viscous)==0.,"intra-element trace mismatch");
    if(rows==6 && recover && support==.45) {
        require(raw[0].group!=raw[1].group,"expected a support change");
        require(std::abs(shear(viscous))<.01 && std::abs(jump(viscous))<.0005,"swirl trace accuracy");
    }
    return std::abs(jump(viscous));
}
}

int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    for(bool frame:{false,true}) {
        check(6,.45,frame,false);
        for(double support:{.30,.45,.50}) {
            double area=check(6,support,frame,true);
            double trace=check(6,support,frame,true,Penalty::Trace);
            if(support==.45)require(trace<.65*area,"manufactured jump did not decrease");
        }
        check(8,.45,frame,true);
    }
}
