#include <arborflow/solver.cuh>
#include <DeviceArray.hpp>
#include "check.hpp"
#include <iomanip>
using namespace arborflow;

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

// Move the lower wall to five different fractional cell positions. Evaluate
// the first fluid-side Q2 trace and its raw derivative independently of
// the three-probe wall stress. Exact stress uses t=(-ny,nx).
void offsets(bool corrected) {
    constexpr int n=128;
    constexpr double time=0.0625;
    double slip=0, gradient=0, stress=0, peak=0, rms=0;
    for(int phase=0;phase<5;phase++) {
        Config c;
        c.n=n;
        c.dt=0.000125;
        c.maxIterations=4;
        c.initial=Initial::Shear;
        c.wallReconstruction=corrected;
        c.motion.speed=c.background.y=(2+phase*0.2)/(n*time);
        Solver solver(c,channel);
        solver.advance(500);
        auto diag=solver.diagnostics();
        require(!diag.failures && diag.weakDivergence<1e-9,"offset projection");
        gpu::DeviceArray<Node> device(9*n*n);
        solver.snapshot(device.data());
        auto nodes=device.download();
        double k=2*std::acos(-1.), decay=exp(-k*k*c.viscosity.v*time);
        double slope=k*decay;
        double wall=time*c.background.y;
        int faces=0, probes=0, points=0;
        double err=0, tau=0;
        // The exact profile is x-independent, so every x trace is equivalent.
        for(int cell=0;cell<n*n;cell++) {
            const Node* p=nodes.data()+9*cell;
            double d=p[0].y-wall;
            double a=p[0].velocity.x.v, b=p[3].velocity.x.v, e=p[6].velocity.x.v;
            double r=-n*d;
            if(r>=0 && r<1) {
                double u=a*(1-r)*(1-2*r)+4*b*r*(1-r)+e*r*(2*r-1);
                double g=n*((4*r-3)*a+(4-8*r)*b+(4*r-1)*e);
                slip+=u*u/n;
                gradient+=std::pow(g/slope-1,2)/n;
                faces++;
            }
            for(int j=0;j<3;j++) {
                auto& sample=p[3*j];
                if(std::abs(sample.y-wall)>=1./n) continue;
                require(sample.shearValid,"invalid wall sample");
                double rel=std::abs(sample.wallShear.v/(-c.viscosity.v*slope)-1);
                tau+=rel*rel;
                peak=std::max(peak,rel);
                probes++;
            }
            for(int j=0;j<40;j++) {
                double s=(j+0.5)/40, y=d+s/n;
                if(y<0 || y>0.5) continue;
                double u=a*(1-s)*(1-2*s)+4*b*s*(1-s)+e*s*(2*s-1);
                err+=std::pow(u-sin(k*y)*decay,2);
                points++;
            }
        }
        require(faces==n && probes>0 && points>0,"wall sampling coverage");
        rms+=err/points;
        stress+=tau/probes;
    }
    std::cout<<"offsets n="<<n<<" corrected="<<corrected<<" slip="<<sqrt(slip/5)
             <<" raw_gradient_rel="<<sqrt(gradient/5)<<" stress_rel="<<sqrt(stress/5)
             <<" peak_stress_rel="<<peak<<" full_RMS="<<sqrt(rms/5)<<'\n';
    if(corrected) require(sqrt(slip/5)<1e-4 && sqrt(gradient/5)<0.025
                          && peak<0.01 && sqrt(rms/5)<2e-4,"moving wall accuracy");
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
    require(previousTotal<2e-4 && previousCore<1e-6 && previousBand<8e-4,
            "fine-grid channel error");
    offsets(false);
    offsets(true);
}
