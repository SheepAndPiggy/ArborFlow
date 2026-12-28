#include <arborflow/solver.cuh>
#include <DeviceArray.hpp>
#include "check.hpp"
#include <iomanip>
using namespace arborflow;
namespace {
constexpr double inner=0.2, outer=0.4;
constexpr double factor=1/(1/(inner*inner)-1/(outer*outer));

// Exact circular Couette flow at t=0. Continue the profile through both
// walls in the initial kernel band, away from the singularity at r=0.
__global__ void annulus(const Cell* cells, int count, Dual spin, double width,
                        Velocity* initial, Boundary* band) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=9*count) return;
    auto c=cells[k/9];
    double x=c.x+c.h*(k%3)*0.5-0.5, y=c.y+c.h*(k/3%3)*0.5-0.5;
    double r=hypot(x,y);
    if(initial) {
        Dual omega=r<inner/2 ? spin : spin*factor*(1/(r*r)-1/(outer*outer));
        initial[k]={-y*omega,x*omega};
        return;
    }
    bool rotor=r<(inner+outer)/2;
    double sign=rotor ? 1 : -1;
    Boundary b{};
    if(r>0) b.normal={sign*x/r,sign*y/r};
    if(rotor) {
        b.wall={-y*spin,x*spin};
        b.wallNormalDerivative={-b.normal.y*spin,b.normal.x*spin};
    }
    band[k]=moments(b,rotor ? r-inner : outer-r,width*c.h);
}
void init(const Config& c, const Cell* cells, Velocity* u) {
    annulus<<<(9*c.n*c.n+127)/128,128>>>(cells,c.n*c.n,c.motion.spin,c.epsilonCells,u,nullptr);
}
void geometry(const Cell* cells, int count, Motion m, double width,
              const int*, double, Boundary* band) {
    annulus<<<(9*count+127)/128,128>>>(cells,count,m.spin,width,nullptr,band);
}
}
int main() {
    std::cout<<std::unitbuf<<std::setprecision(8);
    double standard=0;
    for(int n:{48,96}) for(bool correction:{false,true}) {
        Config c;
        c.n=n;
        c.dt=0.0002;
        c.motion.spin={1,1};
        c.wallReconstruction=correction;
        Solver s(c,geometry,init);
        s.advance(40);
        auto d=s.diagnostics();
        std::cout<<"couette n="<<n<<" correction="<<correction<<" weak="<<d.weakDivergence
                 <<" internal="<<d.interiorDivergence<<" pcg="<<d.maxIterations<<" failed="<<d.failures;
        require(!d.failures && d.weakDivergence<1e-7,"Couette projection");
        gpu::DeviceArray<Node> out(9*n*n);
        s.snapshot(out.data());
        double norm=0, area=0, near=0, nearArea=0, stress[2]{}, tangent[2]{}, weights[2]{};
        int k=0;
        for(auto p:out.download()) {
            double w=(k%3==1 ? 4. : 1.)*(k/3%3==1 ? 4. : 1.);
            ++k;
            double x=p.x-0.5,y=p.y-0.5,r=hypot(x,y);
            if(r<inner || r>outer) continue;
            double omega=factor*(1/(r*r)-1/(outer*outer));
            double e=hypot(p.velocity.x.v+y*omega,p.velocity.y.v-x*omega);
            norm+=w*e*e; area+=w;
            if(std::min(r-inner,outer-r)>=1./n) continue;
            require(p.shearValid,"blocked annulus probe");
            near+=w*e*e; nearArea+=w;
            int i=r>(inner+outer)/2;
            double radius=i ? outer : inner;
            double exact=-2*c.viscosity.v*factor/(radius*radius);
            double rel=p.wallShear.v/exact-1, deriv=p.wallShear.d/exact-1;
            stress[i]+=w*rel*rel;
            tangent[i]+=w*deriv*deriv;
            weights[i]+=w;
        }
        if(!correction) standard=sqrt(near/nearArea);
        if(correction) {
            require(sqrt(near/nearArea)<0.15*standard,"curved wall velocity accuracy");
            for(int i=0;i<2;i++) {
                double limit=n==48 ? 0.012 : 0.003;
                require(sqrt(stress[i]/weights[i])<limit,"curved wall stress");
                require(sqrt(tangent[i]/weights[i])<limit,"curved wall stress derivative");
            }
        }
        std::cout<<" rms="<<sqrt(norm/area)<<" near="<<sqrt(near/nearArea);
        for(int i=0;i<2;i++)
            std::cout<<" shear"<<i<<"="<<sqrt(stress[i]/weights[i])
                     <<" dspin"<<i<<"="<<sqrt(tangent[i]/weights[i]);
        std::cout<<'\n';
    }
}
