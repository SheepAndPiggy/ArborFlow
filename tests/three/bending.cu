#include "three/surface.cuh"
#include "facet_check.cuh"
#include <algorithm>
#include <iomanip>

using namespace diffibm::three;
namespace {
constexpr Point origin{.379,.483,.497};
constexpr double base=.125;
constexpr double shape[3]={.03,0.,.015};

mesh::Geometry layeredBox(std::vector<double>& mode) {
    mesh::Geometry m;
    for(int i=0;i<12;i++) {
        m.positions.push_back({origin.x+(i&1 ? .125 : -.125),
                               origin.y+(i&2 ? .1 : -.1),origin.z+base*(i/4-1)});
        mode.push_back(shape[i/4]);
    }
    for(int axis=0;axis<3;axis++) for(int side=0;side<2;side++) {
        unsigned j=1u<<tangential(axis,0),k=1u<<tangential(axis,1);
        if(side==(axis==1)) std::swap(j,k);
        for(int layer=0;layer<(axis==2 ? 1 : 2);layer++) {
            unsigned i=axis==2 ? 8*side : 4*layer+(side<<axis);
            m.triangles.push_back({i,i+j,i+j+k});
            m.triangles.push_back({i,i+j+k,i+k});
        }
    }
    return m;
}
double2 sample(double z) {
    double t=(z-origin.z)/base;
    if(t<-1) return {shape[0],0};
    if(t>=1) return {shape[2],0};
    double q=t<0 ? -shape[0] : shape[2];
    return {t*q,q/base};
}

// The two closest edges meet at one corner, with distinct off-plane
// projections. Only a query at their symmetry plane is a distance tie.
void checkCorner(Options o,const mesh::Geometry& wall) {
    o.body.speed=o.body.heave=o.body.spin=o.body.stretch=0;
    std::vector<double> mode(12,.015);
    for(int i=4;i<8;i++) mode[i]=0;
    MovingSurface model(o,wall,mode);
    gpu::DeviceArray<Frame> state(1);
    gpu::DeviceArray<int> step(1);
    int n=100;
    step.upload(&n,1);
    setFrame(o.body,step.data(),o.dt,state.data());
    model.pose(state.data(),false);

    constexpr double dx=.006,dy=.008;
    Cell query{{origin.x+.125+dx,origin.y+.1+dy,origin.z},.001};
    gpu::DeviceArray<Cell> cell(1);
    cell.upload(&query,1);
    Grid g{};
    g.cells=cell.data();
    g.locations=nodes;
    g.count=1;
    gpu::DeviceArray<Boundary<diffibm::Dual>> b(nodes);
    model.measure(g,state.data(),1./32,b.data());
    auto v=b.download();
    auto tied=v[0],upper=v[18];
    double derivative=.015/base*sin(2*pi*o.body.frequency*o.dt*n);
    double slope=o.body.bend.v*derivative,den=1+slope*slope;
    double distance=sqrt(dx*dx+dy*dy/den);
    closeTo(tied.distance.v,distance,2e-14,"corner distance");
    closeTo(tied.distance.d,-dy*dy*slope*derivative/(den*den*distance),2e-14,"corner tangent");
    closeTo(tied.normal.z.v,0.,2e-13,"symmetric closest edges");
    closeTo(tied.normal.z.d,0.,2e-13,"symmetric normal tangent");
    closeTo(tied.normal.y.v/tied.normal.x.v,dy/(dx*den),2e-13,"in-plane normal");
    closeTo(upper.normal.z.v/upper.normal.y.v,-slope,2e-13,"unique closest edge");
}
void checkGeometry(Options o,const mesh::Geometry& wall,const std::vector<double>& mode) {
    o.body.speed=o.body.heave=o.body.spin=o.body.stretch=0;
    MovingSurface model(o,wall,mode);
    double m[5];
    gpu::check(cudaMemcpy(m,model.referenceMoments(),sizeof(m),cudaMemcpyDeviceToHost),"bend moment");
    closeTo(m[0],.25*.2*.25,1e-14,"reference volume");
    closeTo(m[4]/m[0],(.03+.015)/4,1e-14,"integrated piecewise mode");
    gpu::DeviceArray<Frame> state(1);
    gpu::DeviceArray<int> step(1);
    int n=100;
    step.upload(&n,1);
    setFrame(o.body,step.data(),o.dt,state.data());
    model.pose(state.data(),true);
    std::vector<mesh::Vec3d> moved(model.vertexCount());
    gpu::check(cudaMemcpy(moved.data(),model.vertices(),moved.size()*sizeof(mesh::Vec3d),
                          cudaMemcpyDeviceToHost),"read posed wing");
    double t=n*o.dt,frequency=2*pi*o.body.frequency;
    for(size_t i=0;i<moved.size();i++)
        closeTo(moved[i].y,wall.positions[i].y+mode[i]*o.body.bend.v*sin(frequency*t),
                1e-14,"bent position");
    Topology mesh;
    mesh.assign(model.mesh(),true);
    auto g=mesh.view();
    gpu::DeviceArray<Boundary<diffibm::Dual>> b(g.count*nodes);
    model.measure(g,state.data(),1./32,b.data());
    std::vector<Cell> cells(g.count);
    gpu::check(cudaMemcpy(cells.data(),g.cells,cells.size()*sizeof(Cell),cudaMemcpyDeviceToHost),"read cells");
    auto wallData=b.download();
    double speed=frequency*cos(frequency*t);
    int count=0;
    for(int k=0;k<g.count*nodes;k++) {
        auto a=wallData[k];
        if(std::abs(a.distance.v)>=1./32) continue;
        auto q=sample(cells[k/nodes].node(k%nodes).z);
        closeTo(a.wall.y.v,o.body.bend.v*q.x*speed,1e-12,"bent wall velocity");
        closeTo(a.wall.y.d,q.x*speed,1e-12,"velocity tangent");
        double slope=o.body.bend.v*q.y*speed;
        closeTo(a.gradient.y.v,slope*a.normal.z.v,1e-12,"normal derivative");
        closeTo(a.strain.z.v,slope*a.normal.y.v,1e-12,"transposed gradient");
        count++;
    }
    require(count>100,"missing bend probes");
    auto broken=mode;
    broken[1]+=.1;
    bool rejected=false;
    try { MovingSurface bad(o,wall,broken); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"incompatible section displacements");
    std::cout<<"bend probes="<<count<<" volume="<<m[0]<<" weighted mode="<<m[4]/m[0]<<'\n';
}

template<class T> struct Metrics { Report r; Load l; SurfaceLoad<T> integral; };
template<class T>
Metrics<T> run(Options o,const mesh::Geometry& wall,const std::vector<double>& mode) {
    Solver<T> flow(o,wall,nullptr,mode);
    flow.sampleLoad();
    flow.advance(60);
    Metrics<T> m;
    m.integral=readIntegral(flow);
    m.r=flow.report();
    gpu::check(cudaMemcpy(&m.l,flow.sampleLoad(),sizeof(Load),cudaMemcpyDeviceToHost),"deformed force");
    std::cout<<"changes="<<m.r.changes<<" weak="<<m.r.fluxDivergence<<" load="<<m.l.valid
             <<" finite="<<m.r.finite<<" failures="<<m.r.pressure.failures<<'\n';
    require(m.l.valid && m.r.finite && !m.r.pressure.failures && m.r.changes>0 &&
            m.r.fluxDivergence<1e-8,"deformed flow");
    return m;
}
}
int main(int argc,char** argv) {
    std::cout<<std::setprecision(12)<<std::unitbuf;
    Options o;
    o.body.origin=origin;
    o.body.bend={.89,1};
    if(argc==2 && std::string(argv[1])=="--wake") {
        o.wakeTolerance=.15;
        o.adaptEvery=4;
    }
    o.dt=.001;
    o.body.speed=.8;
    std::vector<double> mode;
    auto wall=layeredBox(mode);
    checkCorner(o,wall);
    checkGeometry(o,wall,mode);
    auto ref=run<diffibm::Dual>(o,wall,mode);
    double h=1e-6;
    o.body.bend=.89-h;
    auto lo=run<double>(o,wall,mode);
    o.body.bend=.89+h;
    auto hi=run<double>(o,wall,mode);
    require(ref.r.leaves==lo.r.leaves && ref.r.leaves==hi.r.leaves &&
            ref.r.changes==lo.r.changes && ref.r.changes==hi.r.changes,"bending layout changed");
    checkIntegral(ref.integral,lo.integral,hi.integral,h);
    double e=(hi.r.energy.v-lo.r.energy.v)/(2*h);
    double f=(hi.l.force.y.v-lo.l.force.y.v)/(2*h);
    std::cout<<"leaves="<<ref.r.leaves<<" changes="<<ref.r.changes
             <<" energy derivative="<<ref.r.energy.d<<" relative="<<fabs(ref.r.energy.d/e-1)
             <<" force derivative="<<ref.l.force.y.d<<" relative="<<fabs(ref.l.force.y.d/f-1)<<'\n';
    require(fabs(ref.r.energy.d/e-1)<1e-4 && fabs(ref.l.force.y.d/f-1)<1e-4,"bending sensitivity");
}
