#include "three/surface.cuh"
#include "facet_check.cuh"
#include "trajectory.cuh"
#include <OctreeNeighbors.cuh>
#include <iomanip>

using namespace arborflow::three;

namespace {
mesh::Geometry box(Point p,bool membrane) {
    mesh::Geometry shape;
    if(membrane) {
        for(unsigned i=0;i<4;i++) shape.positions.push_back({p.x+(i&1 ? .133 : -.133),
                                                            p.y,p.z+(i&2 ? .12 : -.12)});
        shape.triangles={{0,2,1},{1,2,3}};
    } else {
        for(unsigned i=0;i<8;i++) shape.positions.push_back({p.x+(i&1 ? .133 : -.133),
                                                            p.y+(i&2 ? .082 : -.082),
                                                            p.z+(i&4 ? .12 : -.12)});
        for(int a=0;a<3;a++) for(int s=0;s<2;s++) {
            unsigned i=s<<a,j=1u<<tangential(a,0),k=1u<<tangential(a,1);
            if(s==(a==1)) std::swap(j,k);
            shape.triangles.push_back({i,i+j,i+j+k});
            shape.triangles.push_back({i,i+j+k,i+k});
        }
    }
    return shape;
}

void checkSeamRepair() {
    Options o;
    o.grid={8,4,2};
    o.body.origin={.764,.483,.519};
    o.body.speed=o.body.heave=o.body.spin=o.body.stretch=0;
    o.background.x=.25;
    auto body=box(o.body.origin,false);
    MovingSurface shape(o,body);
    gpu::DeviceArray<Frame> frame(1);
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    setFrame(o.body,step.data(),o.dt,frame.data());
    shape.pose(frame.data(),true);
    // The standalone generator has physical faces. Borrowed invalid
    // meshes must be rejected. An owned surface permits a local repair.
    bool rejected=false;
    try { Flow bad(o,shape.mesh()); }
    catch(const PeriodicImbalance&) { rejected=true; }
    require(rejected,"test requires a periodic level mismatch");
    Flow solved(o,body);
    solved.advance(2);
    auto r=solved.report();
    require(r.finite && !r.pressure.failures && r.leaves>int(shape.leaves().count) &&
            r.fluxDivergence<1e-7,"owned surface was not rebalanced");
    std::cout<<"physical leaves="<<shape.leaves().count<<" periodic leaves="<<r.leaves<<'\n';
    o.periodicSurface=true;
    for(auto& p:body.positions) p.x=o.body.origin.x+4*(p.x-o.body.origin.x);
    rejected=false;
    try { Flow large(o,body); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"overlapping body images accepted");
}

__device__ void maximum(double* dst,double x) {
    if(!isfinite(x)) x=1.e30;
    atomicMax(reinterpret_cast<unsigned long long*>(dst),__double_as_longlong(fabs(x)));
}

// Compare the two complete partitions after a shift of ceil(roots/2)
// roots on all axes. Include every DG trace.
__global__ void compare(Grid a,Grid b,const Tangent* u,const Tangent* v,
                        const Boundary<arborflow::Dual>* p,const Boundary<arborflow::Dual>* q,
                        int step,int* mismatch,double* errors) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=a.count) return;
    unsigned x,y,z;
    morton::decode(a.codes[i],x,y,z);
    unsigned size=a.roots<<(a.unitLevel-1);
    unsigned shift=((a.roots+1)/2)<<(a.unitLevel-1);
    auto key=morton::encode((x+shift)%size,(y+shift)%size,(z+shift)%size);
    auto j=octree::findLeaf(b.codes,b.count,key);
    if(a.count!=b.count || b.codes[j]!=key || a.levels[i]!=b.levels[j] ||
       ((a.flags[i]^b.flags[j])&octree::LeafSurface)) {
        atomicCAS(mismatch,0,step+1);
        return;
    }
    double e=0,t=0,m=0;
    for(int l=0;l<nodes;l++) {
        int r=i*nodes+l,s=j*nodes+l;
        for(int d=0;d<3;d++) {
            e=fmax(e,fabs(u[r][d].v-v[s][d].v));
            t=fmax(t,fabs(u[r][d].d-v[s][d].d));
        }
        m=fmax(m,fabs(p[r].mu0.v-q[s].mu0.v)+fabs(p[r].mu0.d-q[s].mu0.d));
    }
    maximum(errors,e);
    maximum(errors+1,t);
    maximum(errors+2,m);
}
void run(int roots,int steps,bool membrane,bool wake,bool moment=false,bool band=false) {
    require(roots>=6 && roots<=32 && steps>=4,"test dimensions");
    Options o;
    o.grid={roots,3,membrane ? 3u : 2u};
    o.membrane=membrane;
    o.wallBand=band;
    o.membraneShift=o.membraneMoment=moment;
    o.dt=.12/steps;
    o.probeGap=membrane ? 2.5 : 1;
    o.body.origin={.4067,.4863,.4887};
    o.body.heave=.033;
    o.body.spin={.83,1.};
    o.body.stretch=membrane ? 0 : .07;
    o.body.speed=1.2;
    o.background.x=.25;
    o.viscosity=.00025;
    if(wake) { o.wakeTolerance=.08; o.adaptEvery=4; }
    DifferentiableFlow interior(o,box(o.body.origin,membrane));
    o.periodicSurface=true;
    double shift=double((roots+1)/2)/roots;
    o.body.origin={.4067+shift,.4863+shift,.4887+shift};
    auto crossing=box(o.body.origin,membrane);
    DifferentiableFlow wrapped(o,crossing);
    constexpr double h=1.e-6;
    auto perturbed=o;
    perturbed.body.spin=o.body.spin.v-h;
    Flow lower(perturbed,crossing);
    perturbed.body.spin=o.body.spin.v+h;
    Flow upper(perturbed,crossing);
    gpu::DeviceArray<int> mismatch(1);
    gpu::DeviceArray<double> error(3);
    mismatch.fillBytes(0);
    error.fillBytes(0);
    interior.sampleLoad();
    wrapped.sampleLoad();
    for(int i=0;i<=steps;i++) {
        if(i) {
            interior.advance(1);
            wrapped.advance(1);
            lower.advance(1);
            upper.advance(1);
        }
        for(auto g:{lower.grid(),upper.grid()})
            compareTopology<<<blocks(wrapped.grid().count),threads>>>(wrapped.grid(),g,i,mismatch.data());
        compare<<<blocks(interior.grid().count),threads>>>(interior.grid(),wrapped.grid(),
            interior.velocity(),wrapped.velocity(),interior.boundary(),wrapped.boundary(),
            i,mismatch.data(),error.data());
    }
    auto a=interior.report(),b=wrapped.report();
    auto errors=error.download();
    int changed=mismatch.download()[0]-1;
    std::cout<<"roots="<<roots<<" membrane="<<membrane<<" moment="<<moment<<" band="<<band<<" wake="<<wake<<" steps="<<steps
             <<" leaves="<<a.leaves<<"/"<<b.leaves<<" changes="<<a.changes<<"/"<<b.changes
             <<" first_mismatch="<<changed<<" max_W="<<errors[0]<<" dW="<<errors[1]
             <<" mask="<<errors[2]<<" energy="<<a.energy.v<<" dE="<<a.energy.d<<'\n';
    require(changed<0 && a.changes==b.changes && a.changes>0,"periodic root permutation");
    require(a.finite && b.finite && !a.pressure.failures && !b.pressure.failures &&
            a.fluxDivergence<1e-7 && b.fluxDivergence<1e-7,"invalid periodic step");
    require(errors[0]<1e-8 && errors[1]<1e-6 && errors[2]<1e-9,"translated field or sensitivity");
    closeTo(a.energy.v,b.energy.v,1e-10,"periodic energy");
    closeTo(a.energy.d,b.energy.d,1e-9,"periodic energy tangent");
    Load fa,fb;
    gpu::check(cudaMemcpy(&fa,interior.sampleLoad(),sizeof(fa),cudaMemcpyDeviceToHost),"interior force");
    gpu::check(cudaMemcpy(&fb,wrapped.sampleLoad(),sizeof(fb),cudaMemcpyDeviceToHost),"periodic force");
    require(fa.valid && fb.valid,"periodic load interval");
    auto sa=readIntegral(interior),sb=readIntegral(wrapped);
    require(sa.valid && sb.valid,"incomplete surface traces");
    auto low=lower.report(),high=upper.report();
    require(low.finite && high.finite && !low.pressure.failures && !high.pressure.failures,
            "periodic perturbations");
    double fd=(high.energy.v-low.energy.v)/(2*h);
    std::cout<<"periodic energy tangent relative="<<std::abs(b.energy.d/fd-1)<<'\n';
    require(std::abs(b.energy.d/fd-1)<1e-4,"periodic energy tangent to spin");
    checkIntegral(sb,readIntegral(lower),readIntegral(upper),h);
    for(int i=0;i<3;i++) {
        closeTo(fa.force[i].v,fb.force[i].v,1e-9,"periodic momentum load");
        closeTo(fa.force[i].d,fb.force[i].d,1e-8,"periodic momentum load tangent");
        closeTo(sa.pressureForce[i].v,sb.pressureForce[i].v,1e-7,"periodic pressure force");
        closeTo(sa.viscousForce[i].d,sb.viscousForce[i].d,1e-7,"periodic viscous tangent");
        closeTo(sa.moment[i].d,sb.moment[i].d,1e-7,"periodic moment tangent");
    }
}
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf<<std::setprecision(12);
    if(argc==1) {
        checkSeamRepair();
        run(6,80,false,true);
        run(6,80,true,false,true);
#ifdef ARBORFLOW_CHECK_BAND
        run(6,80,true,true,true,true);
#endif
    }
    else if(argc==5) run(std::stoi(argv[1]),std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]));
    else throw std::invalid_argument("usage: test_3d_periodic_surface roots steps sheet wake");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
