#include "airfoil_geometry.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>

using namespace diffibm::three;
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
