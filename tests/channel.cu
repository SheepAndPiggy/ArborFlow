#include <diffibm/solver.cuh>
#include <DeviceArray.hpp>
#include "check.hpp"
#include <iomanip>
using namespace diffibm;

namespace {
// Fluid occupies 0 < (y - V t) mod 1 < 1/2. Both walls translate at V.
__global__ void slab(const Cell* cells, int size, Dual speed, double width,
                     const int* step, double dt, Boundary* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=size) return;
    Cell c=cells[k/9];
    Dual y=c.y+0.5*c.h*(k/3%3)-speed*(*step*dt);
    y=y-floor(y.v);
    bool bottom=y.v<0.25 || y.v>=0.75;
    Dual d=bottom ? (y.v>=0.75 ? y-1 : y) : 0.5-y;
    Boundary b{};
    b.normal.y=bottom ? 1 : -1;
    b.wall.y=speed;
    out[k]=moments(b,d,width*c.h);
}
void channel(const Cell* cells, int count, Motion motion, double width,
             const int* step, double dt, Boundary* out) {
    slab<<<(9*count+127)/128,128>>>(cells,9*count,motion.speed,width,step,dt,out);
    gpu::check(cudaGetLastError(),"moving planar channel");
}
}
int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    double previousTotal=1, previousBand=1, previousCore=1, previousTangent=1;
    for(int n:{16,32,64,128}) {
        Config c;
        c.n=n;
        c.dt=0.000125;
        c.viscosity={0.002,1};
        c.motion.speed=c.background.y=0.25;
        c.initial=Initial::Shear;
        // For x-independent shear B u vanishes and the pressure is constant.
        c.maxIterations=4;
        Solver solver(c,channel);
        solver.advance(500);
        auto diag=solver.diagnostics();
        std::cout<<"channel n="<<n<<" fails="<<diag.failures<<" weak="<<diag.weakDivergence;
        require(!diag.failures && diag.weakDivergence<1e-9,"channel projection");
        gpu::DeviceArray<Node> nodes(9*n*n);
        solver.snapshot(nodes.data());
        double bulk=0, band=0, grad=0, volume=0, area=0;
        double core=0, coreGrad=0, coreArea=0;
        auto data=nodes.download();
        // Fixed midpoint spacing h/64 samples the same normalized wall
        // distances at each level, including when the wall is on a GLL node.
        for(int cell=0;cell<n*n;cell++) {
            const auto* node=data.data()+9*cell;
            for(int j=0;j<64;j++) {
                double r=(j+0.5)/64;
                double y=node[0].y+r/n-c.background.y*diag.time;
                y-=floor(y);
                if(y>0.5) continue;
                double wave=2*std::acos(-1.);
                double exact=sin(wave*y)*exp(-wave*wave*c.viscosity.v*diag.time);
                double l[3]={(1-r)*(1-2*r),4*r*(1-r),r*(2*r-1)};
                for(int i=0;i<3;i++) {
                    double u=0,v=0,du=0;
                    for(int k=0;k<3;k++) {
                        auto a=node[3*k+i].velocity;
                        u+=l[k]*a.x.v;
                        v+=l[k]*a.y.v;
                        du+=l[k]*a.x.d;
                    }
                    double w=i==1 ? 4 : 1;
                    double e=u-exact;
                    double de=du+wave*wave*diag.time*exact;
                    closeTo(v,c.background.y,1e-10,"normal wall velocity");
                    // Distinguish a fixed physical region from d >= h, which
                    // extends closer to the wall every time the mesh is refined.
                    double d=std::min(y,0.5-y);
                    if(d>=1./16) {
                        core+=w*e*e;
                        coreGrad+=w*de*de;
                        coreArea+=w;
                    }
                    if(d>=1./n) {
                        bulk+=w*e*e;
                        grad+=w*de*de;
                        volume+=w;
                    } else {
                        band+=w*e*e;
                        area+=w;
                    }
                }
            }
        }
        double total=sqrt((band+bulk)/(area+volume));
        band=sqrt(band/area);
        core=sqrt(core/coreArea);
        coreGrad=sqrt(coreGrad/coreArea);
        std::cout<<" full_RMS="<<total<<" core_RMS="<<core<<" core_dnu_RMS="<<coreGrad
                 <<" band_RMS="<<band<<" outside_RMS="<<sqrt(bulk/volume)
                 <<" outside_dnu_RMS="<<sqrt(grad/volume)<<'\n';
        require(total<previousTotal && band<previousBand && core<previousCore
                && coreGrad<previousTangent,"channel refinement on fixed domains and wall band");
        previousTotal=total;
        previousBand=band;
        previousCore=core;
        previousTangent=coreGrad;
    }
    require(previousTotal<1e-3 && previousCore<1e-6 && previousBand<5e-3,
            "fine-grid channel error");
}
