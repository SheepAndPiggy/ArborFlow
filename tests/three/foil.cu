#include <arborflow/three/solver.cuh>
#include "three/forest.cuh"
#include "three/sample.cuh"
#include "three/ibm.cuh"
#include "three/membrane.cuh"
#include "three/pressure_trace.cuh"
#include "three/projection.cuh"
#include <SurfaceQueries3D.cuh>
#include <cub/block/block_reduce.cuh>
#include "check.hpp"
#include <algorithm>
#include "trefftz.hpp"
#include <fstream>
#include <iomanip>
#include <vector>

using namespace arborflow::three;
namespace {
using namespace trefftz;
// Each corner probes the interior near its owning facet. The query
// selects a plane. Its separation is then evaluated at the vertex.
__global__ void offsets(surface::LbvhView view,const unsigned* ids,const mesh::Triangle* faces,
                        double width,unsigned long long* maximum) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=view.triangleCount*3) return;
    int k=i/3,j=i%3;
    const auto& tri=view.triangles[k];
    const double* p=tri.v[j];
    const double* n=view.normals[k].v;
    double start[3],end[3];
    for(int d=0;d<3;d++) {
        double b=p[d]+((tri.v[(j+1)%3][d]-p[d])+(tri.v[(j+2)%3][d]-p[d]))/128.;
        start[d]=b-128*DBL_EPSILON*n[d];
        end[d]=b-4*width*n[d];
    }
    auto h=surface::firstSegmentHit(view,start,end);
    if(h.triangle<0) return;
    auto m=view.normals[h.triangle].v;
    double cosine=0,distance=0;
    for(int d=0;d<3;d++) {
        cosine-=n[d]*m[d];
        distance+=(view.triangles[h.triangle].v[0][d]-p[d])*m[d];
    }
    if(cosine<=.5) return;
    double half=fmax(0.,distance/sqrt(2*(1+cosine)));
    auto f=faces[ids[k]];
    unsigned vertex=j==0 ? f.v0 : j==1 ? f.v1 : f.v2;
    // All candidates are nonnegative, so integer ordering is exact.
    if(half<width) atomicMax(maximum+vertex,(unsigned long long)__double_as_longlong(width-half));
}

__device__ Point point(const double* p) { return {p[0],p[1],p[2]}; }

__device__ double offset(const surface::TriangleD& tri,mesh::Triangle face,Point foot,
                         const unsigned long long* maximum) {
    double a=__longlong_as_double(maximum[face.v0]),b=__longlong_as_double(maximum[face.v1]);
    double c=__longlong_as_double(maximum[face.v2]);
    auto p=point(tri.v[0]),u=point(tri.v[1])-p,v=point(tri.v[2])-p;
    auto cp=cross(u,v);
    double y=dot(foot-p,cross(v,cp)),z=dot(foot-p,cross(cp,u));
    return fmax(0.,a+((b-a)*y+(c-a)*z)/dot(cp,cp));
}

// Uniform initial velocity and rigid translation have zero spatial
// derivative. The BDIM candidate is (1-mu0)*up before layer correction.
// No analytical section, pressure or added mass is supplied here.
__global__ void predict(Grid g,surface::LbvhView wall,const unsigned* ids,const mesh::Triangle* faces,
                        const unsigned long long* maximum,Point up,double eps,double floor,
                        double* w,Point* u,Boundary<double>* band,bool balance) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.locations) return;
    int k=g.representative(i);
    auto x=g.cells[k/nodes].node(k%nodes);
    double p[3]={x.x,x.y,x.z};
    auto near=surface::nearestSurfacePoint(wall,p);
    double d=near.sign*near.distance;
    double shift=0.;
    if(maximum && d> -eps && d<membraneOffset(eps)+2*eps) {
        int id=near.triangle;
        shift=offset(wall.triangles[id],faces[ids[id]],point(near.point),maximum);
    }
    auto b=moments(Boundary<double>{},d-shift,eps);
    double s=1.;
    if(balance && shift>0 && b.distance>0 && b.distance<2*eps)
        s+=sheet::window(b.distance/eps)*shift/(eps*b.mu0);
    for(int j=k;j>=0;j=g.next(j)) {
        u[j]=up*(1.-s*b.mu0);
        w[j]=s*(floor+(1.-floor)*b.mu0);
        band[j]=b;
    }
}

__global__ void integrate(Grid g,const Point* u,Point up,double* result) {
    using Sum=cub::BlockReduce<double,threads>;
    __shared__ typename Sum::TempStorage storage;
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    double v=0.,b=0.;
    if(c<g.count) {
        double h=g.cells[c].h;
        for(int i=0;i<nodes;i++) v+=mass(i)*dot(up,u[c*nodes+i]);
        v*=h*h*h;
        for(double x:divergence(g,u,c).v) b+=x*x/(h*h*h);
    }
    double momentum=Sum(storage).Sum(v);
    __syncthreads();
    double weak=Sum(storage).Sum(b);
    if(!threadIdx.x) {
        atomicAdd(result,momentum);
        atomicAdd(result+1,weak);
    }
}

struct Flux { double wall,mid; };
__device__ Point fluxAt(Grid g,const Point* v,Point p) {
    unsigned m=g.roots<<(g.unitLevel-1);
    unsigned c=octree::findLeaf(g.codes,g.count,morton::encode(unsigned(m*p.x),unsigned(m*p.y),unsigned(m*p.z)));
    auto s=(p-g.cells[c].lo)*(1./g.cells[c].h);
    return evaluateQ2(v+nodes*c,s);
}
__global__ void leakage(Grid g,Point up,int count,const Point* v,
                        const PressureSite<double>* sample,Flux* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=2*count) return;
    auto point=sample[i];
    auto center=(point.point+sample[(i+count)%(2*count)].point)*.5;
    out[i]={dot(fluxAt(g,v,point.point)-up,point.normal),dot(fluxAt(g,v,center)-up,up)};
}
// First non-constant Neumann mode of an exterior wedge. x and y
// measure distances from the tip along/normal to a face of the wedge.
__device__ double harmonic(double x,double y,double exponent) {
    return pow(hypot(x,y),exponent)*cos(exponent*atan2(y,x));
}
struct Edge2D {
    Point tip,tangent,normal;
    double exponent;
};
__global__ void recoverTip(Grid g,int n,int count,Point up,const double* pressure,const double* support,
                           Edge2D t,const PressureSite<double>* sites,const PressureTrace<double>* wall,
                           double r,double* corrected) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    auto a=sites[i],b=sites[count+i];
    auto d=a.point-t.tip;
    double x=dot(d,t.tangent),y=dot(d,t.normal);
    double reach=r+2./n;
    double raw=wall[i].pressure-wall[count+i].pressure;
    double f=fmax(0.,fmin(1.,2.-hypot(x,y)/reach));
    if(!f) {corrected[i]=raw;return;}
    auto p=a.point+a.normal*r,q=b.point+b.normal*r;
    bool valid=true;
    double plus=interpolate(g,n,pressure,p,support,valid);
    double minus=interpolate(g,n,pressure,q,support,valid);
    double s=dot(p-t.tip,t.tangent)+membraneOffset(.5/n);
    double v=dot(p-t.tip,t.normal);
    // Remove the known linear potential before scaling the odd
    // part. The displaced numerical tip is one half-width farther out.
    double ratio=harmonic(x,y,t.exponent)/harmonic(s,v,t.exponent);
    double jump=ratio*(plus-minus+dot(up,p-q))-dot(up,a.point-b.point);
    corrected[i]=valid ? raw+(jump-raw)*f*f*(3-2*f) : NAN;
}
struct Mean {
    double sq=0,ref=0,weight=0;
    void add(double x,double exact,double dx) { sq+=(x-exact)*(x-exact)*dx; ref+=exact*exact*dx; weight+=dx; }
    double rms() const { return sqrt(sq/weight); }
    double relative() const { return sqrt(sq/ref); }
};
struct Error { double jump,edge,aft,tail,leak; };
Error trial(int roots,int level,Section a,double angle,double phase,int mode,int panels,const char* path) {
    int n=roots<<(level-1);
    bool shield=mode==2 || mode==4;
    double h=1./n,eps=mode==0 ? h : h/2;
    double floor=mode>=2 ? fmax(1.e-12,minimumMobility*h*h*h) : minimumMobility;
    Pose pose{{.5-.5*a.chord*cos(angle)+.13*h,.5-.5*a.chord*sin(angle)+phase*h,.5},
              {-sin(angle),cos(angle),0.}};
    auto shape=foil(a,pose,panels);
    surface::SurfaceData wall;
    wall.build(shape);
    Forest forest({roots,level,3});
    forest.update(wall.view());
    Topology mesh;
    mesh.assign(forest.mesh(),true,level);
    auto g=mesh.view();
    require(g.mortarCount>0,"foil requires local refinement");
    gpu::DeviceArray<mesh::Triangle> faces;
    faces.upload(shape.triangles);
    gpu::DeviceArray<unsigned long long> width;
    auto ids=wall.sortedTriangleIds().data();
    if(shield) {
        width.resizeDiscard(shape.positions.size());
        width.fillBytes(0);
        offsets<<<blocks(3*wall.triangleCount()),threads>>>(wall.view(),ids,faces.data(),
                                                           membraneOffset(eps),width.data());
    }
    int size=g.count*nodes;
    gpu::DeviceArray<Boundary<double>> band(size);
    gpu::DeviceArray<double> weights(size),pq(size),support(g.count),balance(2);
    gpu::DeviceArray<Point> u(size),flux(size);
    predict<<<blocks(g.locations),threads>>>(g,wall.view(),ids,faces.data(),width.data(),
                                              pose.up,eps,floor,weights.data(),u.data(),band.data(),mode==2);
    PressureOptions options;
    options.tolerance=1.e-12;
    Projection projection(options);
    projection.prepare(g,weights.data());
    projection.project(u.data());
    reconstructFlux(g,u.data(),flux.data());
    balance.fillBytes(0);
    integrate<<<blocks(g.count),threads>>>(g,u.data(),pose.up,balance.data());
    auto check=balance.download();
    SolveStats stats{};
    gpu::check(cudaMemcpy(&stats,projection.stats(),sizeof(stats),cudaMemcpyDeviceToHost),"foil pressure");
    require(stats.calls==1 && !stats.failures && sqrt(check[1])<1.e-7,"foil projection");
    // Unit impulse, so no division by a time increment.
    pressureField(g,projection.impulse(),nullptr,1.,pq.data());
    fluidSupport(g,eps,band.data(),support.data());

    std::vector<PressureSite<double>> query(2*panels);
    std::vector<double> area(panels),xc(panels),exact(panels);
    double bodyArea=0,ref=0;
    for(int i=0;i<panels;i++) {
        auto a0=a.upper(i*pi/panels),a1=a.upper((i+1)*pi/panels);
        auto z=.5*(a0+a1),t=(a1-a0)/abs(a1-a0);
        for(int j=0;j<2;j++) {
            int sign=j ? -1 : 1;
            auto normal=pose.vector(t.imag(),-sign*t.real());
            auto p=pose.map(z.real(),sign*z.imag(),.431);
            query[i+j*panels]={p,normal,sign*t.real()};
        }
        xc[i]=z.real()/a.chord;
        area[i]=a0.real()-a1.real();
        exact[i]=a.jump((i+.5)*pi/panels);
        require(area[i]>0 && exact[i]>0,"analytical section");
        ref+=area[i]*exact[i];
        bodyArea+=2*z.imag()*area[i];
    }
    require(fabs((ref+bodyArea)/a.massPlusArea()-1)<1.e-4,"independent added mass");
    gpu::DeviceArray<PressureSite<double>> sites;
    sites.upload(query);
    gpu::DeviceArray<PressureTrace<double>> pressure(2*panels);
    gpu::DeviceArray<Flux> speed(2*panels);
    TraceData<double> data{g,n,eps,4.-eps*n,pq.data(),support.data(),projection.stats()};
    pressureAtSites(data,sites.data(),2*panels,pressure.data());
    leakage<<<blocks(2*panels),threads>>>(g,pose.up,panels,flux.data(),sites.data(),speed.data());
    auto jump=pressure.download();
    auto defect=speed.download();
    std::vector<double> restored(panels);
    if(shield) {
        gpu::DeviceArray<double> result(panels);
        // Extract the wedge from only the two incident panels.
        auto pt=shape.positions[0],adjacent=shape.positions[2];
        double dx=adjacent.x-pt.x,dy=adjacent.y-pt.y,l=hypot(dx,dy);
        auto top=query[0].normal,bot=query[panels].normal;
        double cosine=top.x*bot.x+top.y*bot.y;
        Edge2D te{{pt.x,pt.y,.431},{dx/l,dy/l,0.},top,pi/(pi+acos(std::clamp(cosine,-1.,1.)))};
        recoverTip<<<blocks(panels),threads>>>(g,n,panels,pose.up,pq.data(),support.data(),te,
                                               sites.data(),pressure.data(),4./n,result.data());
        restored=result.download();
    }
    std::ofstream file;
    if(path) {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(path);
        file<<"x_c,exact,pressure_jump,normal_upper,normal_lower,midline,edge_jump\n"<<std::setprecision(14);
    }
    Mean whole,nose,bulk,te,normal,mid,trailing,corner,combined;
    double adjusted=0.;
    double impulse=0;
    int bad=0;
    for(int i=0;i<panels;i++) {
        if(!jump[i].valid || !jump[i+panels].valid) { ++bad; continue; }
        double x=xc[i],dx=area[i],p=(jump[i].pressure-jump[panels+i].pressure);
        impulse+=p*dx;
        double response=shield ? restored[i] : p;
        adjusted+=response*dx;
        combined.add(response,exact[i],dx);
        if(x>.9) corner.add(response,exact[i],dx);
        whole.add(p,exact[i],dx);
        (x<.1 ? nose : x>.9 ? te : bulk).add(p,exact[i],dx);
        mid.add(defect[i].mid,0,dx);
        if(x>.9) trailing.add(defect[i].mid,0,dx);
        normal.add(defect[i].wall,0,dx);
        normal.add(defect[i+panels].wall,0,dx);
        if(path) file<<x<<','<<exact[i]<<','<<p<<','<<defect[i].wall<<','<<defect[i+panels].wall<<','<<defect[i].mid<<','<<response<<'\n';
    }
    std::cout<<"mode="<<mode<<" n="<<n<<" chord="<<a.chord<<" ch="<<a.chord*n<<" lambda="<<a.lambda
             <<" power="<<a.power<<" angle="<<angle<<" phase="<<phase<<" polygons="<<panels<<" bad="<<bad
             <<" leaves="<<g.count<<" it="<<stats.iterations<<" mass="<<(check[0]-bodyArea)/ref
             <<" impulse="<<impulse/ref<<" jump="<<whole.relative()<<" front="<<nose.relative()
             <<" bulk="<<bulk.relative()<<" aft="<<te.relative()<<" wall="<<normal.rms()
             <<" edge="<<combined.relative()<<" tail="<<corner.relative()<<" net="<<adjusted/ref
             <<" mid="<<mid.rms()<<" midAft="<<trailing.rms()<<" weak="<<sqrt(check[1])<<std::endl;
    require(!bad && std::isfinite(impulse+check[0]+adjusted+whole.sq+normal.sq+mid.sq),"incomplete pressure profile");
    return {whole.relative(),combined.relative(),te.relative(),corner.relative(),trailing.rms()};
}
} // namespace
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(11);
    if(argc==1) {
        for(auto a:{Section{.25,.09,2.},Section{.25,.12,1.93}}) {
            auto regular=trial(8,5,a,.33,.125,0,256,nullptr);
            auto thin=trial(8,5,a,.33,.125,2,256,nullptr);
            auto widthOnly=trial(8,5,a,.33,.125,4,256,nullptr);
            require(thin.jump<widthOnly.jump,"foil displacement correction");
            require(thin.jump<.10 && thin.jump<regular.jump && thin.leak<.01 &&
                    thin.leak<.1*regular.leak,"foil pressure barrier or penetration");
            require(thin.edge<.04 && thin.tail<.06 && thin.tail<.3*thin.aft,
                    "foil pressure singularity");
        }
        return 0;
    }
    int roots=argc>1 ? std::stoi(argv[1]) : 8;
    int level=argc>2 ? std::stoi(argv[2]) : 5;
    double chord=argc>3 ? std::stod(argv[3]) : .25;
    double angle=argc>4 ? std::stod(argv[4]) : 0;
    double phase=argc>5 ? std::stod(argv[5]) : .17;
    double lambda=argc>6 ? std::stod(argv[6]) : .09;
    double power=argc>7 ? std::stod(argv[7]) : 2.;
    int mode=argc>8 ? std::stoi(argv[8]) : 2;
    int panels=argc>9 ? std::stoi(argv[9]) : 256;
    require(roots>=4 && roots<=128 && level>=3 && level<=10 && phase>=-2 && phase<=2 &&
            isfinite(angle) && chord>=.03125 && chord<=.5 && lambda>.001 && lambda<.2 &&
            power>=1.85 && power<=2 && panels>=128 && panels<=1024 && argc<=11 && mode>=0 && mode<=4,
            "expected roots level chord angle phase shape exponent mode panels [CSV]");
    trial(roots,level,{chord,lambda,power},angle,phase,mode,panels,argc>10 ? argv[10] : nullptr);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
