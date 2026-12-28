#include "hill_geometry.cuh"
#include "check.hpp"

using namespace arborflow::three;
namespace {
// A point can be below the flat crest in x, yet be closer to the
// adjacent cubic. The outward fan from the corner is also admissible.
__global__ void projected(double* err) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    bool corner=k&1,reverse=k&2;
    double s=(k/4+.5)/256;
    double t=corner ? hill::cap : 3.36+.12*s;
    auto p=hill::hill(t);
    double nx=corner ? .02*s : -p.slope/sqrt(1+p.slope*p.slope);
    double ny=sqrt(1-nx*nx);
    double d=corner ? 4. : -10.;
    double x=(t+d*nx)/252.;
    auto b=hill::distance({reverse ? 1.-x : x,hill::bed+(p.height+d*ny)/252.,.5},1./48);
    if(reverse) nx=-nx;
    err[k]=fmax(fabs(b.distance-d/252.),hypot(b.normal.x-nx,b.normal.y-ny));
}
}
int main() try {
    gpu::DeviceArray<double> errors(1024);
    projected<<<8,128>>>(errors.data());
    double worst=0.;
    for(double e:errors.download()) {
        require(std::isfinite(e) && e<1.e-11,"hill projection at the clipped crest");
        worst=std::max(worst,e);
    }
    std::cout<<"crest projection max="<<worst<<'\n';
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
