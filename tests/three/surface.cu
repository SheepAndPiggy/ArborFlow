#include "three/surface.cuh"
#include "check.hpp"
#include <algorithm>
#include <array>
#include <iomanip>
using namespace arborflow::three;
namespace {
constexpr Point origin{.418,.524,.472},half{.135,.093,.119};
mesh::Geometry box() {
    mesh::Geometry g;
    for(int i=0;i<8;i++)
        g.positions.push_back({origin.x+(i&1 ? half.x : -half.x),
                               origin.y+(i&2 ? half.y : -half.y),
                               origin.z+(i&4 ? half.z : -half.z)});
    for(int a=0;a<3;a++) for(int s=0;s<2;s++) {
        unsigned i=s<<a,j=1u<<tangential(a,0),k=1u<<tangential(a,1);
        if(s==(a==1)) std::swap(j,k);
        g.triangles.push_back({i,i+j,i+j+k});
        g.triangles.push_back({i,i+j+k,i+k});
    }
    return g;
}
double exact(Point x,const Body& b,double t,double delta) {
    const double w=2*pi*b.frequency;
    double co=cos(b.spin.v*t),si=sin(b.spin.v*t);
    double a=exp((b.stretch.v+delta)*sin(w*t));
    double dx=x.x-origin.x-b.speed.v*t,dy=x.y-origin.y-b.heave.v*sin(w*t);
    double u=std::abs(co*dx+si*dy)-a*half.x;
    double v=std::abs(co*dy-si*dx)-half.y/a;
    double z=std::abs(x.z-origin.z)-half.z;
    return std::hypot(std::max(u,0.),std::max(v,0.),std::max(z,0.))+std::min(std::max({u,v,z}),0.);
}
// Rotate the reference box infinitesimally about a fixed material
// vertex or edge midpoint. At contact the signed distance stays zero,
// but the angle-weighted pseudonormal must rotate with the shape.
void checkContact(const mesh::Geometry& wall,bool vertex) {
    Options cfg;
    cfg.body.origin=origin;
    cfg.body.speed=cfg.body.spin=cfg.body.heave=cfg.body.stretch=0.;
    auto p=wall.positions[7];
    if(!vertex) p.z=origin.z;
    std::vector<Point> values;
    for(auto x:wall.positions)values.push_back({p.y-x.y,x.x-p.x,0.});
    gpu::DeviceArray<Point> seed;
    seed.upload(values);
    MovingSurface model(cfg,wall,{},SurfaceDesign{{},{seed.data(),seed.size()}});
    seed.fillBytes(0);
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    gpu::DeviceArray<Frame> frame(1);
    setFrame(cfg.body,step.data(),cfg.dt,frame.data());
    model.pose(frame.data(),false);
    gpu::DeviceArray<Cell> cell(1);
    Cell first{{p.x,p.y,p.z},.0001};
    cell.upload(&first,1);
    Grid g{};
    g.count=1;
    g.locations=nodes;
    g.cells=cell.data();
    gpu::DeviceArray<Boundary<arborflow::Dual>> field(nodes);
    model.measure(g,frame.data(),1./32,field.data());
    auto b=field.download()[0];
    double c=1./std::sqrt(vertex?3.:2.);
    closeTo(b.distance.v,0.,1.e-13,"contact distance");
    closeTo(b.distance.d,0.,1.e-13,"fixed material point tangent");
    closeTo(b.normal.x.v,c,1.e-13,"contact normal x");
    closeTo(b.normal.y.v,c,1.e-13,"contact normal y");
    closeTo(b.normal.x.d,-c,1.e-13,"contact normal x tangent");
    closeTo(b.normal.y.d,c,1.e-13,"contact normal y tangent");
    closeTo(b.normal.z.d,0.,1.e-13,"contact normal z tangent");
}
// A closed slab with two competing opposite faces. Away from its
// edges the two relevant distances and normals are known exactly.
void checkMedial() {
    constexpr double width=.014,eps=1./32;
    auto wall=box();
    for(auto& p:wall.positions)p.y=origin.y+std::copysign(width,p.y-origin.y);
    Options cfg;
    cfg.smoothSolid=true;
    cfg.body.origin=origin;
    cfg.body.speed=cfg.body.spin=cfg.body.heave=cfg.body.stretch=0.;
    gpu::DeviceArray<Point> seed;
    seed.upload(std::vector<Point>(wall.positions.size(),{0.,1.,0.}));
    MovingSurface model(cfg,wall,{},SurfaceDesign{{},{seed.data(),seed.size()}});
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    gpu::DeviceArray<Frame> frame(1);
    setFrame(cfg.body,step.data(),cfg.dt,frame.data());
    model.pose(frame.data(),false);
    auto moments=[](double y) {
        double d=-width+fabs(y),b=-width-fabs(y);
        double w=std::pow(d/b,1024);
        double t=std::min(1.,(b-d)*32./d);
        double c=t*t*t*(10.-15.*t+6.*t*t);
        double s=(d+(b-d)*w/(1.+w)*(1.-c))/eps;
        double f=.5*(1.+s+sin(pi*s)/pi);
        double g=eps*c*(.25*(1.-s*s)-(s*sin(pi*s)+(1.+cos(pi*s))/pi)/(2.*pi));
        return std::array<double,3>{f,g,c};
    };
    gpu::DeviceArray<Boundary<arborflow::Dual>> field(nodes);
    gpu::DeviceArray<Cell> cell(1);
    Grid g{};
    g.count=1;g.locations=nodes;g.cells=cell.data();
    for(double y:{-.0003,-.00008,0.,.00008,.0003}) {
        Cell p{{origin.x+.026,origin.y+y,origin.z-.031},.0001};
        cell.upload(&p,1);
        model.measure(g,frame.data(),eps,field.data());
        auto b=field.download()[0];
        closeTo(b.distance.v,-width+fabs(y),1.e-13,"exact slab distance");
        auto ref=moments(y);
        constexpr double h=1.e-9;
        auto lo=moments(y+h),hi=moments(y-h);
        arborflow::Dual values[]={b.mu0,b.mu1,b.extension};
        for(int k=0;k<3;k++) {
            closeTo(values[k].v,ref[k],1.e-11,"medial support");
            double derivative=(hi[k]-lo[k])/(2*h);
            closeTo(values[k].d,derivative,2.e-6*(1.+fabs(derivative)),"medial tangent");
        }
        if(y!=0.)closeTo(b.normal.y.v,std::copysign(1.,y),1.e-12,"slab side");
    }
}
void checkReuse(const mesh::Geometry& wall) {
    Options o;
    o.body.origin=origin;
    o.body.speed=o.body.spin=o.body.heave=o.body.stretch=0;
    o.background.x=.25;
    o.viscosity.d=1;
    DifferentiableFlow cached(o,wall),reference(o,wall);
    gpu::DeviceArray<arborflow::Dual> command(1);
    command.fillBytes(0);
    auto compare=[&]{
        auto a=cached.report(),b=reference.report();
        require(a.finite && b.finite && !a.pressure.failures && !b.pressure.failures &&
                a.leaves==b.leaves && a.changes==b.changes,"stationary reuse");
        closeTo(a.energy.v,b.energy.v,1.e-13,"stationary energy");
        closeTo(a.energy.d,b.energy.d,1.e-12,"stationary sensitivity");
        return a;
    };
    // A borrowed zero command forces a fresh pose and pressure setup.
    cached.advance(8);
    reference.advance(8,command.data());
    auto first=compare();
    require(!first.changes && std::abs(first.energy.d)>1.e-8,"steady geometry still advances the flow");
    arborflow::Dual speed{2.,1.};
    command.upload(&speed,1);
    cached.advance(12,command.data());
    reference.advance(12,command.data());
    compare();
    cached.advance(2);
    reference.advance(2);
    compare();
    cached.reset();
    cached.advance(8);
    auto replay=cached.report();
    closeTo(first.energy.d,replay.energy.d,1e-12,"stationary reuse after reset");

    o.body.spin={0.,1.};
    o.viscosity.d=0;
    DifferentiableFlow tangent(o,wall);
    tangent.advance(5);
    auto q=tangent.report();
    require(q.finite && !q.pressure.failures && std::abs(q.energy.d)>1e-10,
            "zero nominal speed lost motion derivative");
}
}
int main() {
    std::cout<<std::setprecision(12)<<std::unitbuf;
    Options cfg;
    cfg.body.origin=origin;
    cfg.body.stretch={0.21,1.};
    cfg.body.spin=1.37;
    cfg.dt=.001;
    auto wall=box();
    checkReuse(wall);
    checkContact(wall,false);
    checkContact(wall,true);
    checkMedial();
    MovingSurface generator(cfg,wall);
    auto shifted=cfg;
    shifted.body.origin.x-=.03;
    MovingSurface offCenter(shifted,wall);
    arborflow::Dual m[4];
    gpu::check(cudaMemcpy(m,offCenter.referenceMoments(),sizeof(m),cudaMemcpyDeviceToHost),"body moments");
    closeTo(m[0].v,8*half.x*half.y*half.z,1e-14,"box volume");
    closeTo(m[1].v/m[0].v,.03,1e-13,"off-center moment");
    closeTo(std::abs(m[2].v)+std::abs(m[3].v),0,1e-14,"centred moments");
    gpu::DeviceArray<Frame> frame(1);
    gpu::DeviceArray<int> step(1);
    Topology mesh;
    for(int i:{0,100,300}) {
        step.upload(&i,1);
        setFrame(cfg.body,step.data(),cfg.dt,frame.data());
        generator.pose(frame.data(),true);
        auto view=generator.mesh();
        if(i) require(!mesh.same(view.view.tree),"expected vertex-driven adaptivity");
        mesh.assign(view);
        auto grid=mesh.view();
        constexpr double eps=1./32;
        gpu::DeviceArray<Boundary<arborflow::Dual>> data(27*grid.count);
        generator.measure(grid,frame.data(),eps,data.data());
        std::vector<Cell> cells(grid.count);
        gpu::check(cudaMemcpy(cells.data(),grid.cells,grid.count*sizeof(Cell),cudaMemcpyDeviceToHost),"check cells");
        auto values=data.download();
        // No history in this independent copy. The moving copy can
        // contain hints from a different pose and Morton ordering.
        MovingSurface cold(cfg,wall);
        cold.pose(frame.data(),true);
        cold.measure(grid,frame.data(),eps,data.data());
        auto reference=data.download();
        double worst=0,worstTangent=0,normalError=0;
        int band=0;
        for(int k=0;k<grid.count*27;k++) {
            auto x=cells[k/27].node(k%27);
            auto b=values[k];
            auto fresh=reference[k];
            closeTo(b.distance.v,fresh.distance.v,1.e-13,"stale triangle bound");
            closeTo(b.mu0.d,fresh.mu0.d,1.e-11,"stale shape derivative");
            for(int a=0;a<3;a++) {
                closeTo(b.normal[a].v,fresh.normal[a].v,1.e-12,"normal changed with search history");
                closeTo(b.normal[a].d,fresh.normal[a].d,1.e-10,"normal derivative changed with search history");
            }
            double time=i*cfg.dt;
            double d=exact(x,cfg.body,time,0);
            double s=std::clamp(d/eps,-1.,1.);
            double mask=0.5*(1+s+sin(pi*s)/pi);
            closeTo(b.mu0.v,mask,1e-11,"triangle SDF sign or distance");
            if(std::abs(d)>=eps) continue;
            band++;
            double fd=(exact(x,cfg.body,time,1e-6)-exact(x,cfg.body,time,-1e-6))/2e-6;
            double normal=0;
            for(int a=0;a<3;a++) normal+=b.normal[a].v*b.normal[a].v;
            normalError=std::max(normalError,std::abs(normal-1));
            worst=std::max(worst,std::abs(b.distance.v-d));
            worstTangent=std::max(worstTangent,std::abs(b.distance.d-fd));
        }
        std::cout<<"vertices="<<generator.vertexCount()<<" step="<<i<<" leaves="<<grid.count
                 <<" mortars="<<grid.mortarCount<<" band="<<band<<" shape_max="<<worst
                 <<" tangent_max="<<worstTangent<<" normal_max="<<normalError<<'\n';
        require(worst<1e-11 && worstTangent<1e-7 && normalError<1e-10 && band>300,"surface accuracy");
    }
    for(int bad=0;bad<2;bad++) {
        auto broken=wall;
        if(bad) for(auto& t:broken.triangles) std::swap(t.v0,t.v1);
        else broken.triangles.pop_back();
        bool failed=false;
        try { MovingSurface invalid(cfg,broken); }
        catch(const std::invalid_argument&) { failed=true; }
        require(failed,"invalid surface accepted");
    }
    DifferentiableFlow solver(cfg,wall);
    solver.advance(24);
    auto r=solver.report();
    std::cout<<"steps="<<r.step<<" changes="<<r.changes<<" energy="<<r.energy.v<<" dE="<<r.energy.d
             <<" weak="<<r.weakDivergence<<" fails="<<r.pressure.failures<<'\n';
    require(r.finite && r.changes>0 && !r.pressure.failures && r.weakDivergence<1e-7 &&
            std::abs(r.energy.d)>1e-9,"deformed surface solve");
    auto energy=[&](double delta) {
        Options o=cfg;
        o.body.stretch={cfg.body.stretch.v+delta,0};
        Flow perturbed(o,wall);
        perturbed.advance(24);
        auto a=perturbed.report();
        require(a.finite && a.leaves==r.leaves && a.changes==r.changes &&
                !a.pressure.failures,"vertex perturbation mesh changed");
        return a.energy.v;
    };
    double fd=(energy(1e-6)-energy(-1e-6))/2e-6;
    std::cout<<"surface FD="<<fd<<" relative="<<std::abs(fd/r.energy.d-1)<<'\n';
    require(std::abs(fd/r.energy.d-1)<1e-4,"vertex-driven trajectory derivative");
}
