#include "airfoil_contour.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>

using namespace arborflow::three;
namespace {
constexpr int count=2048;
constexpr double eps=.01;

__global__ void analytic(Point* errors) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    // Evaluate independently offset points on both sides and both
    // signs of distance. The smallest offset stays off the medial axis.
    double t=(i+.5)/count;
    auto f=aero::curve(t);
    double den=hypot(2*t,f.d);
    Point e{};
    for(int sign=-1;sign<=1;sign+=2) for(int side=-1;side<=1;side+=2) {
        Point n{-f.d/den,side*2*t/den,0};
        double r=sign*1.e-6;
        auto b=aero::distance(t*t+r*n.x,side*f.y+r*n.y,eps);
        e.x=fmax(e.x,fabs(b.distance-r*aero::chord));
        e.y=fmax(e.y,fabs(b.normal.x-n.x));
        e.z=fmax(e.z,fabs(b.normal.y-n.y));
        if(!isfinite(b.distance+b.normal.x+b.normal.y)) e.x=1.;
    }
    errors[i]=e;
}
__global__ void branches(Boundary<double>* b,double* t) {
    b[0]=aero::distance(0.,0.,eps);
    b[1]=aero::distance(.015625,0.,eps);
    b[2]=aero::distance(.98,0.,eps);
    b[3]=aero::distance(1.,0.,eps);
    b[4]=aero::distance(1.003,-.004,eps);
    // Both inputs have three stationary points on the upper curve.
    t[0]=aero::nearest(.01563,1.e-7);
    t[1]=aero::nearest(.01565,1.e-7);
    b[5]=moments(Boundary<double>{},-.002775839506794917*aero::chord,eps);
}

__global__ void exactFlux(Grid g,double center,Point* flux) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.count*nodes)return;
    auto p=g.cells[i/nodes].node(i%nodes);
    double x=(p.x-aero::nose)/aero::chord,y=(p.y-center)/aero::chord;
    double a=.5+p.z/g.span();
    flux[i]={a*(x+x*x),-2*a*x*y,0.};
}
void contour(int roots,int span,double phase) {
    GridOptions opt{roots,3,3,span};
    double center=.5+phase/(roots*4);
    Forest forest(opt);
    aero::refine(forest,roots*4,center,opt.span());
    Topology mesh;
    mesh.assign(forest.mesh());
    auto g=mesh.view();
    gpu::DeviceArray<Point> m(g.count*nodes);
    gpu::DeviceArray<aero::contour::Check> work(blocks(g.count));
    gpu::DeviceArray<aero::contour::Flux> out(1);
    exactFlux<<<blocks(m.size()),threads>>>(g,center,m.data());
    aero::contour::measure(g,m.data(),center,work.data(),out.data());
    auto q=out.download()[0];
    require(!q.bad && q.segments>0,"contour pieces");
    // In chord units div u = .5 + z/span. Its span mean is one.
    // The exact area follows by integrating 4t Y(t). RMS values
    // use independent high-precision surface integrals, <a^2>=13/12.
    std::cout<<"contour roots="<<roots<<" segments="<<q.segments
             <<" length="<<q.length<<" net="<<q.net<<" rms="<<q.rms<<'\n';
    closeTo(q.length,2.03909936000373722,2.e-12,"perimeter");
    closeTo(q.net,.0807721739228278691,2.e-13,"divergence theorem");
    closeTo(q.rms,.1002569710982015,2.e-12,"normal rms");
    closeTo(q.slipRms,1.0471100201021721,2.e-12,"tangential rms");
    closeTo(q.peak,.4214104814596192,2.e-13,"one-sided peak");
}

void symmetry(double angle,std::vector<Point>& v) {
    Options o;
    o.grid={16,3,3,1};
    o.body.origin.y=.5;
    o.body.speed=o.body.spin=o.body.stretch=o.body.heave=0.;
    o.dt=aero::chord/1024;
    o.stationaryBoundary=true;
    o.adaptEvery=0;
    o.background={cos(angle),sin(angle),0};
    o.viscosity=aero::chord/1000.;
    o.epsilonCells=.5;
    o.wale=0.;
    Forest mesh(o.grid);
    aero::refine(mesh,64,.5,o.grid.span());
    Flow q(o,mesh.mesh(),nullptr,aero::band);
    q.advance(16);
    auto f=q.report();
    require(f.finite && !f.pressure.failures && f.mortars && f.fluxDivergence<1.e-8,"airfoil projection");
    std::vector<Point> xyz;
    for(int i=0;i<60;i++) {
        // p is a one-sided Q1 trace. Reflection swaps the two leaves
        // on a horizontal face. Also check strictly interior points.
        double y=.5+copysign(i%2 ? .069 : .0625,angle);
        if(!(i%2) && angle<0.) y=std::nextafter(y,0.);
        xyz.push_back({.265+.008*i,y,.025});
    }
    gpu::DeviceArray<Point> in;
    gpu::DeviceArray<Probe<double>> out(xyz.size());
    in.upload(xyz);
    q.sample(in.data(),xyz.size(),out.data());
    for(auto p:out.download()) {
        require(p.valid,"mirrored fluid probe");
        v.push_back({p.velocity.x,p.velocity.y,p.pressure});
    }
}
}
int main() try {
    std::cout<<std::setprecision(12);
    gpu::DeviceArray<Point> errors(count);
    analytic<<<blocks(count),threads>>>(errors.data());
    double d=0.,n=0.;
    for(auto e:errors.download()) {
        d=std::max(d,e.x);
        n=std::max({n,e.y,e.z});
    }
    std::cout<<"offset_error="<<d<<" normal_error="<<n<<'\n';
    require(d<2.e-15 && n<2.e-12,"analytic distances");
    gpu::DeviceArray<Boundary<double>> values(6);
    gpu::DeviceArray<double> foot(2);
    branches<<<1,1>>>(values.data(),foot.data());
    auto v=values.download();
    closeTo(v[0].distance,0.,0.,"nose");
    closeTo(v[0].normal.x,-1.,0.,"nose normal");
    closeTo(v[1].distance,-.015625*aero::chord,1.e-15,"axial nose projection");
    closeTo(v[1].extension,1.,1.e-15,"unique nose projection keeps ghost reconstruction");
    closeTo(v[2].mu1,v[5].mu1*.137135672836597,2.e-15,"averaged first moment");
    closeTo(v[2].normal.y,0.,0.,"medial direction");
    closeTo(v[2].extension,0.,0.,"no unique ghost ray");
    closeTo(v[3].distance,0.,0.,"tip");
    closeTo(v[4].distance,.005*aero::chord,1.e-15,"wedge distance");
    closeTo(v[4].normal.y,-.8,1.e-13,"tip normal");
    auto roots=foot.download();
    // Independent roots of the complete degree-15 polynomial.
    closeTo(roots[0],.00009371949260665,1.e-12,"minimum near nose");
    closeTo(roots[1],.0149800223095463,1.e-12,"minimum away from nose");
    contour(12,1,.21);
    contour(16,2,0.);
    contour(18,3,-.36);
    std::vector<Point> plus,minus;
    symmetry(pi/30,plus);
    symmetry(-pi/30,minus);
    double diff=0.;
    for(size_t i=0;i<plus.size();i++)
        diff=std::max({diff,std::abs(plus[i].x-minus[i].x),std::abs(plus[i].y+minus[i].y),
                      std::abs(plus[i].z-minus[i].z)});
    std::cout<<"reflection_error="<<diff<<'\n';
    require(diff<1.e-8,"velocity and pressure reflection");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
