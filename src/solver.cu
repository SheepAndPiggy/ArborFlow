#include <arborflow/solver.cuh>
#include "pressure.cuh"
#include "wall.cuh"
#include <algorithm>
#include <cmath>
#include <climits>

namespace arborflow {
namespace {
bool valid(Dual a) { return std::isfinite(a.v) && std::isfinite(a.d); }
void validate(const Config& cfg, bool custom) {
    auto m=cfg.motion;
    if(cfg.n<3 || cfg.n>15000 || !valid(cfg.viscosity) || cfg.viscosity.v<0 ||
       !std::isfinite(cfg.background.x) || !std::isfinite(cfg.background.y) || !std::isfinite(cfg.dt) || cfg.dt<=0 ||
       !(cfg.tolerance>0 && cfg.tolerance<1) || cfg.maxIterations<0 ||
       !std::isfinite(cfg.epsilonCells) || cfg.epsilonCells<=0)
        throw std::invalid_argument("invalid grid, flow, time or projection settings");
    if(custom) return;
    if(!valid(m.radius) || !valid(m.heave) || !valid(m.speed) || !valid(m.spin) ||
       !valid(m.stretch) || !std::isfinite(m.x0) || !std::isfinite(m.y0) ||
       !std::isfinite(m.frequency) || m.radius.v<0 || (m.radius.v==0 && m.radius.d!=0))
        throw std::invalid_argument("invalid motion or derivative at zero radius");
    double eps=cfg.epsilonCells/cfg.n, ratio=std::exp(std::abs(m.stretch.v));
    if(m.radius.v>0 && (eps>=m.radius.v/(ratio*ratio*ratio) || m.radius.v*ratio+eps>=0.5))
        throw std::invalid_argument("kernel exceeds ellipse reach or overlaps periodic image");
}
bool seeded(const Config& cfg) {
    auto m=cfg.motion;
    return cfg.viscosity.d || m.radius.d || m.speed.d || m.heave.d || m.spin.d || m.stretch.d;
}
__global__ void initialField(Config config, const Cell* cells, Velocity* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=9*config.n*config.n) return;
    auto c=cells[k/9];
    double x=2*pi*(c.x+0.5*c.h*(k%3)), y=2*pi*(c.y+0.5*c.h*(k/3%3));
    if(config.initial==Initial::TaylorGreen) u[k]={sin(x)*cos(y),-cos(x)*sin(y)};
    else if(config.initial==Initial::Shear) u[k]={config.background.x+sin(y),config.background.y};
    else u[k]={config.background.x,config.background.y};
}
__global__ void tick(int* step) { ++*step; }
__global__ void average(int count, const Velocity* a, const Velocity* b, Velocity* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<count) u[k]=(a[k]+b[k])*0.5;
}
__device__ double eval(Modes m, int i, int j) {
    return m.c+(i-1)*m.x+(j-1)*(m.y+(i-1)*m.xy);
}
__global__ void pack(int size, double dt, const Cell* cells, const Boundary* band,
                     const Velocity* u, const Velocity* projected, const Modes* q, const Modes* dq, Node* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=size) return;
    int c=k/9, i=k%3, j=k/3%3;
    Cell cell=cells[c];
    Dual p{eval(q[c],i,j),eval(dq[c],i,j)};
    out[k]={cell.x+0.5*cell.h*i,cell.y+0.5*cell.h*j,u[k],projected[k],p*(cell.h/dt),band[k].mu0,{},false};
}
__global__ void extractValues(int size, const Velocity* u, Vector* v) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<size) v[k]={u[k].x.v,u[k].y.v};
}
// Reporting is off the stepping path. A fixed reduction order also makes
// finite-difference checks of scalar objectives reproducible.
__global__ void summarize(int n, const int* steps, double dt, const Cell* cells,
                          const Boundary* band, const Velocity* u, const Vector* v,
                          const Vector* physical, const Velocity* flux,
                          const Convergence* pcg, Diagnostics* result) {
    struct Sums { double energy, derivative, weak, strong, solid, solidArea, slip, area, stencil, fluid, fluidArea, mass, jump; };
    __shared__ Sums sums[threads];
    Sums a{};
    for(int c=threadIdx.x;c<n;c+=threads) {
        auto cell=cells[c];
        auto b=transpose(cell,c,v);
        a.weak+=b.c*b.c+3*(b.x*b.x+b.y*b.y)+9*b.xy*b.xy;
        auto p=transpose(cell,c,physical);
        a.stencil+=p.c*p.c+3*(p.x*p.x+p.y*p.y)+9*p.xy*p.xy;
        for(int l=0;l<9;l++) {
            int k=c*9+l, i=l%3, j=l/3;
            double w=weight(i)*weight(j);
            auto energy=norm2(u[k])*band[k].mu0*(0.5*w);
            a.energy+=energy.v;
            a.derivative+=energy.d;
            double slip=norm2(u[k]-band[k].wall).v;
            if(band[k].mu0.v==0) {
                a.solid+=w*slip;
                a.solidArea+=w;
            }
            double fraction=w*band[k].mu0.v*(1-band[k].mu0.v);
            a.slip+=fraction*slip;
            a.area+=fraction;
            double div=0, local=0, mass=0;
            constexpr double d[3][3]={{-3,4,-1},{-1,0,1},{1,-4,3}};
            for(int r=0;r<3;r++) {
                div+=d[i][r]*v[9*c+3*j+r].x+d[j][r]*v[9*c+3*r+i].y;
                mass+=d[i][r]*flux[9*c+3*j+r].x.v+d[j][r]*flux[9*c+3*r+i].y.v;
                local+=d[i][r]*physical[9*c+3*j+r].x+d[j][r]*physical[9*c+3*r+i].y;
            }
            if(band[k].distance.v>=0) {
                a.fluid+=w*local*local;
                a.fluidArea+=w;
            }
            a.strong+=w*div*div;
            a.mass+=w*mass*mass;
            if(i==2) a.jump=fmax(a.jump,fabs(flux[k].x.v-flux[9*cell.neighbor[1]+3*j].x.v));
            if(j==2) a.jump=fmax(a.jump,fabs(flux[k].y.v-flux[9*cell.neighbor[3]+i].y.v));
        }
    }
    int i=threadIdx.x;
    sums[i]=a;
    __syncthreads();
    for(int offset=threads/2;offset;offset/=2) {
        if(i<offset) {
            auto b=sums[i+offset];
            a.energy+=b.energy; a.derivative+=b.derivative;
            a.weak+=b.weak; a.strong+=b.strong;
            a.solid+=b.solid; a.solidArea+=b.solidArea;
            a.slip+=b.slip; a.area+=b.area;
            a.mass+=b.mass; a.jump=fmax(a.jump,b.jump);
            a.stencil+=b.stencil; a.fluid+=b.fluid; a.fluidArea+=b.fluidArea;
            sums[i]=a;
        }
        __syncthreads();
    }
    // n = 1/h^2. L2 divergence has the inverse h from differentiation.
    if(i==0) *result={*steps,pcg->maxIterations,pcg->failures,*steps*dt,
                      {a.energy/n,a.derivative/n},sqrt(a.weak),sqrt(a.strong),
                      a.solidArea>0 ? sqrt(a.solid/a.solidArea) : 0.,
                      a.area>0 ? sqrt(a.slip/a.area) : 0.,
                      sqrt(a.stencil),a.fluidArea>0 ? sqrt(a.fluid*n/a.fluidArea) : 0.,
                      sqrt(a.mass),a.jump};
}
}
struct Solver::Impl {
    Config cfg;
    int count;
    bool tangent;
    BoundaryLauncher geometry;
    gpu::DeviceArray<int> inverse;
    gpu::DeviceArray<Cell> grid;
    gpu::DeviceArray<int> step;
    gpu::DeviceArray<Boundary> band;
    gpu::DeviceArray<Velocity> u, freeFlow, predictor, corrector;
    gpu::DeviceArray<Velocity> physical, flux;
    Projection projection;
    int scheduled=0;
    Impl(Config config, BoundaryLauncher custom, InitialLauncher initial)
        : cfg(config), count(cfg.n*cfg.n), tangent(custom || initial || seeded(cfg)),
          geometry(custom ? custom : measure), grid(makeGrid(cfg.n,&inverse)),
          step(1), band(count*9), u(count*9), freeFlow(count*9), predictor(count*9),
          corrector(count*9),
          physical(cfg.wallReconstruction && (custom || cfg.motion.radius.v>0) ? count*9 : 0),
          flux(count*9), projection(count) {
        step.fillBytes(0);
        if(initial) initial(cfg,grid.data(),freeFlow.data());
        else initialField<<<blocks(9*count),threads>>>(cfg,grid.data(),freeFlow.data());
        prepare();
        constrain(u.data());
        recover(u.data());
    }
    void prepare() {
        geometry(grid.data(),count,cfg.motion,cfg.epsilonCells,step.data(),cfg.dt,band.data());
        projection.prepare(grid.data(),band.data());
    }
    void constrain(Velocity* dst) {
        immerse(grid.data(),count,band.data(),freeFlow.data(),dst);
        projection.project(grid.data(),dst,cfg.maxIterations,cfg.tolerance,tangent);
    }
    const Velocity* recover(const Velocity* projected) {
        massFlux(grid.data(),count,projected,flux.data());
        if(physical.empty()) return projected;
        reconstruct(grid.data(),inverse.data(),cfg.n,cfg.epsilonCells,band.data(),projected,physical.data());
        return physical.data();
    }
    void advance() {
        tick<<<1,1>>>(step.data());
        if(geometry!=measure || cfg.motion.radius.v>0) prepare();
        const auto* stencil=physical.empty() ? u.data() : physical.data();
        predict(grid.data(),count,u.data(),stencil,flux.data(),cfg.viscosity,cfg.dt,freeFlow.data());
        constrain(predictor.data());
        stencil=recover(predictor.data());
        predict(grid.data(),count,u.data(),stencil,flux.data(),cfg.viscosity,cfg.dt,freeFlow.data());
        constrain(corrector.data());
        average<<<blocks(9*count),threads>>>(9*count,predictor.data(),corrector.data(),u.data());
        gpu::check(cudaGetLastError(),"Heun step");
        recover(u.data());
    }
};

Solver::Solver(Config config, BoundaryLauncher custom, InitialLauncher initial) {
    validate(config,custom!=nullptr);
    if(!config.maxIterations) config.maxIterations=std::max(320,10*config.n);
    impl_=std::make_unique<Impl>(config,custom,initial);
}
Solver::~Solver()=default;
void Solver::advance(int steps) {
    if(steps<0 || steps>INT_MAX-impl_->scheduled) throw std::invalid_argument("invalid step count");
    for(int i=0;i<steps;i++) impl_->advance();
    impl_->scheduled+=steps;
}
const Velocity* Solver::velocity() const {
    return impl_->physical.empty() ? projected() : impl_->physical.data();
}
const Velocity* Solver::projected() const { return impl_->u.data(); }
const Velocity* Solver::transportFlux() const { return impl_->flux.data(); }
const Cell* Solver::cells() const { return impl_->grid.data(); }
const Boundary* Solver::boundary() const { return impl_->band.data(); }
Diagnostics Solver::diagnostics() const {
    const auto& s=*impl_;
    gpu::DeviceArray<Diagnostics> output(1);
    // Reports are copied byte-for-byte, including host ABI alignment gaps.
    output.fillBytes(0);
    gpu::DeviceArray<Vector> values(9*s.count);
    extractValues<<<blocks(9*s.count),threads>>>(9*s.count,projected(),values.data());
    gpu::DeviceArray<Vector> stencil(9*s.count);
    extractValues<<<blocks(9*s.count),threads>>>(9*s.count,velocity(),stencil.data());
    summarize<<<1,threads>>>(s.count,s.step.data(),s.cfg.dt,cells(),boundary(),projected(),
                             values.data(),stencil.data(),transportFlux(),s.projection.status(),output.data());
    gpu::check(cudaGetLastError(),"diagnostics");
    return output.download()[0];
}
void Solver::snapshot(Node* deviceOutput) const {
    const auto& s=*impl_;
    // Initialize the trailing padding after Node::shearValid before export.
    gpu::check(cudaMemsetAsync(deviceOutput,0,sizeof(Node)*9*s.count),"clear snapshot");
    pack<<<blocks(9*s.count),threads>>>(9*s.count,s.cfg.dt,cells(),boundary(),velocity(),projected(),
        s.projection.pressure(),s.projection.tangentPressure(),deviceOutput);
    gpu::check(cudaGetLastError(),"snapshot");
    recoverShear(s.inverse.data(),s.cfg.n,s.cfg.epsilonCells,s.cfg.viscosity,
                 boundary(),projected(),deviceOutput);
}
} // namespace arborflow
