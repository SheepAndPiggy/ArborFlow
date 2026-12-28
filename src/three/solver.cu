#include <arborflow/three/solver.cuh>
#include "forest.cuh"
#include "ibm.cuh"
#include "membrane.cuh"
#include "projection.cuh"
#include "pressure_trace.cuh"
#include "report.cuh"
#include "probe.cuh"
#include "transfer.cuh"
#include "surface.cuh"
#include "surface_load.cuh"
#include "vtu.cuh"
#include <climits>
#include <cmath>
#include <type_traits>
#include <utility>

namespace arborflow::three {
namespace {
bool finite(Dual x) { return std::isfinite(x.v) && std::isfinite(x.d); }
bool atRest(const Body& b) {
    for(auto v:{b.speed,b.heave,b.spin,b.stretch,b.bend})
        if(v.v!=0 || v.d!=0) return false;
    return true;
}
void validate(const Options& o,bool custom,bool external) {
    if(o.grid.roots<2 || o.grid.roots>256 || o.grid.level<1 || o.grid.level>12 ||
       o.grid.zRoots()<1 || o.grid.zRoots()>o.grid.roots ||
       !std::isfinite(o.wakeTolerance) || o.wakeTolerance<0 ||
       o.adaptEvery<0 || !std::isfinite(o.dt) || o.dt<=0 ||
       !finite(o.viscosity) || o.viscosity.v<0 || !finite(o.wale) || o.wale.v<0 ||
       !std::isfinite(o.epsilonCells) || o.epsilonCells<=0 ||
       !std::isfinite(o.probeGap) || o.probeGap<1 ||
       (o.immersed && o.wallReconstruction &&
        (o.kernelCells()+o.probeGap+2)/(o.grid.roots<<(o.grid.level-1))>=1))
        throw std::invalid_argument("invalid octree, wall probe, viscosity, LES or temporal parameters");
    for(int a=0;a<3;a++)
        if(!std::isfinite(o.background[a]) || !std::isfinite(o.body.origin[a]) || !finite(o.drive[a]))
            throw std::invalid_argument("non-finite initial velocity, drive or origin");
    auto b=o.body;
    if(!finite(b.speed) || !finite(b.spin) || !finite(b.heave) || !finite(b.stretch) ||
       !finite(b.radius) || !finite(b.bend) || !std::isfinite(b.frequency))
        throw std::invalid_argument("non-finite body parameter");
    if(custom && !o.immersed) throw std::invalid_argument("custom boundary requires immersed=true");
    if(!external && (!(b.radius.v>0) || b.radius.v*std::exp(std::abs(b.stretch.v))>=0.5))
        throw std::invalid_argument("refinement ellipsoid must fit in the periodic box");
    if(o.immersed && !custom) {
        double eps=o.epsilonCells/(o.grid.roots<<(o.grid.level-1));
        double ratio=std::exp(std::abs(b.stretch.v));
        if(!(eps<b.radius.v/(ratio*ratio*ratio) && b.radius.v*ratio+eps<0.5))
            throw std::invalid_argument("BDIM thickness exceeds reach or overlaps a periodic image");
    }
}
template<class T>
__global__ void tick(int* step, ControlState* state,const T* spinOffset,const T* bendSpeed,double dt) {
    ++*step;
    Dual speed=spinOffset ? Dual(*spinOffset) : Dual(0);
    Dual rate=bendSpeed ? Dual(*bendSpeed) : Dual(0);
    state->jump=speed.v!=state->speed.v || speed.d!=state->speed.d ||
                rate.v!=state->bendSpeed.v || rate.d!=state->bendSpeed.d;
    state->speed=speed;
    state->angle=state->angle+state->speed*dt;
    state->bendSpeed=rate;
    state->bend=state->bend+state->bendSpeed*dt;
}
template<class T>
__global__ void uniform(int n,Point background,Vec<T>* u) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) u[i]={background.x,background.y,background.z};
}
template<class T>
__global__ void predict(int n,Vec<T>* base,double dt,Tangent drive,Vec<T>* trial,
                        const Vec<T>* projected=nullptr,const Boundary<T>* band=nullptr) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    auto v=base[i];
    if(projected) {
        // Only the momentum operator uses normal recovery. The two
        // immersed stages retain the projected normal base component.
        auto normal=band[i].normal;
        v=v+normal*dot(projected[i]-v,normal);
        base[i]=v;
    }
    trial[i]=v+(trial[i]+convert<T>(drive))*dt;
}
template<class T>
__global__ void combine(int n,const Vec<T>* predictor,Vec<T>* u) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) u[i]=(predictor[i]+u[i])*0.5;
}
template<class T> T select(Dual x) { return scalar<T>(x); }
}

template<class T> struct Solver<T>::Impl {
    Options cfg;
    InitialLauncher<T> initial;
    BoundaryLauncher<T> custom;
    WallLauncher<T> traction;
    WallProfile<T> profile;
    SourceLauncher<T> source=nullptr;
    int resolution,scheduled=0,changes=0;
    double epsilon,solidMobility=minimumMobility;
    std::unique_ptr<Forest> forest;
    std::unique_ptr<MovingSurface> surface;
    Topology current,next;
    gpu::DeviceArray<Sources> sources;
    gpu::DeviceArray<int> step{1};
    gpu::DeviceArray<Frame> frame{1};
    gpu::DeviceArray<ControlState> control{1};
    gpu::DeviceArray<Vec<T>> u,trial,first,flux,physical;
    gpu::DeviceArray<Boundary<T>> band;
    gpu::DeviceArray<double> weight,dweight;
    gpu::DeviceArray<T> fluid,support,pressureScratch,sheetScale;
    gpu::DeviceArray<unsigned char> visible;
    gpu::DeviceArray<PressureMoment<T>> pressureMoments;
    SurfaceQuadrature<T> integration;
    bool remapPressure=false,staticGeometry=false;
    Projection projection;
    Momentum<T> momentum;
    Monitor<T> monitor;

    Impl(Options o,InitialLauncher<T> init,BoundaryLauncher<T> boundary,
         const mesh3d::DeviceMesh3D* external,const mesh::Geometry* triangles=nullptr,
         std::span<const double> spanMode={},SurfaceDesign design={})
        : cfg(o),initial(init),custom(boundary),projection(o.pressure) {
        validate(cfg,custom || triangles,external || triangles);
        if(cfg.grid.zRoots()!=cfg.grid.roots && (!external || (cfg.immersed && !custom)))
            throw std::invalid_argument("a reduced span requires an external mesh and its own wall");
        if(cfg.wallBand && (!triangles || !cfg.wallReconstruction))
            throw std::invalid_argument("wall band requires an imported surface and wall recovery");
        if(o.periodicSurface && !triangles)
            throw std::invalid_argument("periodic surface motion requires imported triangles");
        if(cfg.smoothSolid && (!triangles || cfg.membrane))
            throw std::invalid_argument("smooth solid projection requires an imported closed surface");
        if(cfg.membraneMoment && !cfg.membraneShift)
            throw std::invalid_argument("membrane moment matching needs mid-surface recovery");
        if(cfg.membraneShift && (!cfg.membrane || !cfg.wallReconstruction))
            throw std::invalid_argument("mid-surface recovery requires a reconstructed membrane");
        if(cfg.membrane && ((!triangles && !custom) ||
                            cfg.body.stretch.v!=0 || cfg.body.stretch.d!=0))
            throw std::invalid_argument("a membrane needs a mid-surface without stretch or a custom boundary");
        if(cfg.membrane && !spanMode.empty() && !cfg.membraneShift)
            throw std::invalid_argument("membrane bending requires physical mid-surface recovery");
        if((cfg.body.bend.v!=0 || cfg.body.bend.d!=0) && spanMode.empty())
            throw std::invalid_argument("bending requires a surface and spanwise mode");
        if(cfg.wakeTolerance>0 && (external || custom))
            throw std::invalid_argument("flow refinement needs an internally managed mesh and wall");
        if((cfg.stationaryBoundary || cfg.fixedMask) && (!custom || !external))
            throw std::invalid_argument("a cached mask requires an external mesh and wall callback");
        resolution=o.grid.roots<<(o.grid.level-1);
        epsilon=o.kernelCells()/resolution;
        // Leakage through a numerical sheet of width O(h) scales
        // like mobility/h. Target O(h^2) until the conditioning guard.
        if(cfg.membrane) {
            double h=1./resolution;
            solidMobility=std::fmax(1.e-12,minimumMobility*h*h*h);
        }
        if(external) {
            checkMesh(*external);
            current.assign(*external,cfg.immersed && (!custom || cfg.stationaryBoundary || cfg.fixedMask),cfg.grid.level);
        } else if(triangles) {
            if(!(cfg.body.radius.v>0) || cfg.body.radius.d!=0)
                throw std::invalid_argument("a reference surface uses its own size, use a stretch or motion seed");
            if(!std::is_same_v<T,Dual> && !design.direction.empty())
                throw std::invalid_argument("a surface direction needs DifferentiableFlow");
            surface=std::make_unique<MovingSurface>(cfg,*triangles,spanMode,design);
            if(cfg.wakeTolerance>0 || cfg.periodicSurface || cfg.wallBand)
                forest=std::make_unique<Forest>(cfg.grid);
            if(cfg.wallBand) {
                double radius=2*epsilon+(cfg.membrane ? membraneOffset(epsilon) : 0.);
                forest->protectWall(sheetReach(radius,cfg.membrane && !spanMode.empty()));
            }
        } else forest=std::make_unique<Forest>(cfg.grid);
        reset();
    }
    void checkMesh(const mesh3d::DeviceMesh3D& mesh) const {
        Topology::check(mesh);
        if(mesh.view.tree.grid.rootCount[0]!=unsigned(cfg.grid.roots) ||
           mesh.view.tree.grid.rootCount[2]!=unsigned(cfg.grid.zRoots()) ||
           mesh.view.tree.grid.unitLevel < unsigned(cfg.grid.level))
            throw std::invalid_argument("external root count or Morton resolution is incompatible");
    }
    int size() const { return nodes*current.view().count; }
    double shift() const { return cfg.membraneShift ? membraneOffset(epsilon) : 0.; }
    bool corrected() const { return cfg.immersed && cfg.wallReconstruction; }
    // Between steps the first-stage workspace holds the projection
    // before ghost recovery, with the exterior mass weight removed.
    const Vec<T>* unweighted() const { return cfg.membraneMoment ? first.data() : u.data(); }
    const Vec<T>* velocity() const { return corrected() ? physical.data() : u.data(); }

    void resize() {
        int n=size();
        u.resizeDiscard(n);
        trial.resizeDiscard(n);
        first.resizeDiscard(n);
        flux.resizeDiscard(n);
        if(corrected()) physical.resizeDiscard(n);
        weight.resizeDiscard(n);
        if constexpr(std::is_same_v<T,Dual>) dweight.resizeDiscard(n);
        if(cfg.immersed) {
            band.resizeDiscard(n);
            support.resizeDiscard(n/nodes);
            fluid.resizeDiscard(n);
            if(cfg.membraneMoment) sheetScale.resizeDiscard(n);
        }
    }

    Visibility visibility() const {
        if(!surface) return {};
        return {surface->bvh(),cfg.membrane ? membraneOffset(epsilon) : 0.,visible.data()};
    }
    void prepare(bool topology,const Sources* map=nullptr) {
        if(!topology && (!cfg.immersed || cfg.stationaryBoundary)) return;
        auto g=current.view();
        if(cfg.immersed) {
            if(surface) surface->measure(g,frame.data(),epsilon,band.data());
            else if(custom) custom(g,frame.data(),epsilon,step.data(),cfg.dt,band.data());
            else measure(g,frame.data(),epsilon,band.data());
            if(!topology && cfg.fixedMask) return;
            fluidSupport(g,epsilon,band.data(),support.data());
#if __has_include(<SurfaceQueries3D.cuh>)
            if(surface) {
                visible.resizeDiscard(g.locations);
                checkVisibility(g,epsilon,resolution,cfg.probeGap,visibility(),band.data(),support.data(),visible.data());
            }
#endif
        }
        mobility(g,band.data(),fluid.data(),weight.data(),dweight.data(),solidMobility);
        if(cfg.membraneMoment)
            sheet::prepare(g,band.data(),epsilon,cfg.viscosity.v>0,sheetScale.data(),weight.data(),dweight.data());
        projection.prepare(g,weight.data(),dweight.data(),topology,map);
    }
    void constrain(gpu::DeviceArray<Vec<T>>& dst,Stage stage=Stage::Independent) {
        if(cfg.immersed) immerse(current.view(),band.data(),trial.data(),dst.data(),sheetScale.data());
        else dst.swap(trial);
        if(traction && stage!=Stage::Independent) {
            bool predictor=stage==Stage::Predictor;
            // At the predictor, u holds W^n and the previous U^n is in
            // physical. At the corrector physical contains W_1.
            traction(cfg,{current.view(),band.data(),predictor ? physical.data() : nullptr,
                          predictor ? u.data() : physical.data(),trial.data(),dst.data()});
        }
        projection.project(dst.data(),stage);
    }
    void reconstruct(const Vec<T>* projected) {
        auto g=current.view();
        reconstructFlux(g,projected,flux.data());
        if(cfg.membraneMoment) {
            // After the predictor, trial is dead until evaluate(). At
            // every completed state the first stage is free instead.
            auto dst=projected==first.data() ? trial.data() : first.data();
            sheet::recoverProjection(size(),band.data(),sheetScale.data(),projected,dst);
            projected=dst;
        }
        if(profile) {
            gpu::check(cudaMemcpyAsync(physical.data(),projected,size()*sizeof(Vec<T>),cudaMemcpyDeviceToDevice),
                       "initialize custom wall profile");
            profile(cfg,g,band.data(),projected,physical.data());
        } else if(corrected()) recover(g,epsilon,resolution,band.data(),support.data(),projected,
                                     physical.data(),cfg.probeGap,shift(),visible.data());
    }
    TraceData<T> pressureData() {
        pressureScratch.resizeDiscard(size_t(size())+1);
        three::pressureField(current.view(),projection.impulse(),projection.derivative(),cfg.dt,pressureScratch.data());
        T* reference=cfg.immersed ? pressureScratch.data()+size() : nullptr;
        if(reference)
            fluidPressureReference(current.view(),band.data(),pressureScratch.data(),pressureMoments,reference);
        return {current.view(),resolution,epsilon,cfg.probeGap,pressureScratch.data(),
                support.data(),projection.stats(),reference,shift(),visibility()};
    }
    TraceMotion traceMotion() const {
        return {frame.data(),surface ? surface->mode() : SpanMode{},
                cfg.background,cfg.drive,cfg.viscosity,cfg.dt,scheduled==0,!initial,
                cfg.stationaryBoundary,bool(custom),cfg.periodicSurface || (!surface && !custom)};
    }
    void pressureOnWall(TraceData<T> data,PressureTrace<T>* out) const {
        if(remapPressure || traction || profile || source) {
            gpu::check(cudaMemsetAsync(out,0,size()*sizeof(*out)),"invalidate auxiliary pressure");
            return;
        }
        pressureAtFeet(data,band.data(),unweighted(),traceMotion(),out);
    }
    void updateGeometry(bool adapt) {
        // For a coupled surface/flow layout, feed the posed LBVH to
        // AdaptiveLayout3D directly: splitLeaves needs mutable storage.
        if(surface) surface->pose(frame.data(),adapt && !forest);
        if(!adapt || !forest) return;
        if(surface) forest->update(surface->bvh(),cfg.periodicSurface ? frame.data() : nullptr);
        else if(!cfg.immersed && cfg.wakeTolerance>0) forest->roots();
        else forest->update(frame.data());
    }
    mesh3d::DeviceMesh3D layout() {
        return forest ? forest->mesh() : surface->mesh();
    }
    void importLayout(Topology& target,mesh3d::DeviceMesh3D mesh) {
        bool index=cfg.immersed && (!custom || cfg.stationaryBoundary || cfg.fixedMask);
        try {
            target.assign(mesh,index,cfg.grid.level);
        } catch(const PeriodicImbalance&) {
            // AdaptiveMotion3D balances physical faces. Opposite box
            // faces may require extra splits. Rebuild from the same
            // posed LBVH before transferring any state. Only an owned
            // surface can provide this repair for subsequent frames.
            if(!surface || forest) throw;
            forest=std::make_unique<Forest>(cfg.grid);
            forest->update(surface->bvh());
            target.assign(forest->mesh(),index,cfg.grid.level);
        }
    }
    void reset() {
        step.fillBytes(0);
        control.fillBytes(0);
        scheduled=changes=0;
        remapPressure=false;
        // A geometry derivative can move a nominally static body. Cache
        // only if both primal and tangent kinematics are time invariant.
        staticGeometry=cfg.immersed && !custom && !cfg.wakeTolerance && atRest(cfg.body);
        projection.clearStats();
        monitor.reset();
        setFrame(cfg.body,step.data(),cfg.dt,frame.data(),control.data());
        updateGeometry(true);
        if(surface || forest) importLayout(current,layout());
        // Re-evaluate the prescribed initial field on the actual leaves.
        // Resampling avoids carrying unresolved root interpolation error.
        for(int pass=1;;pass++) {
            resize();
            if(initial) initial(current.view(),cfg,trial.data());
            else uniform<<<blocks(size()),threads>>>(size(),cfg.background,trial.data());
            gpu::check(cudaGetLastError(),"initial velocity");
            if(!initial || cfg.wakeTolerance<=0 || pass>=cfg.grid.level ||
               !forest->refineWake<T>(current.view(),trial.data(),nullptr,cfg.wakeTolerance)) break;
            current.assign(layout(),cfg.immersed);
        }
        prepare(true);
        constrain(u);
        reconstruct(u.data());
    }
    void transferTo(const mesh3d::DeviceMesh3D& mesh,bool includeTrial) {
        importLayout(next,mesh);
        auto from=current.view(), to=next.view();
        sources.resizeDiscard(to.count);
        mapSources(from,to,sources.data());
        // The flux and stage buffers are dead at this point. Reuse their
        // storage so old and new meshes never need two full workspaces.
        flux.resizeDiscard(nodes*to.count);
        transfer(from,to,sources.data(),u.data(),flux.data());
        u.swap(flux);
        if(includeTrial) {
            first.resizeDiscard(nodes*to.count);
            transfer(from,to,sources.data(),trial.data(),first.data());
            trial.swap(first);
        }
        // flux now owns the pre-transfer base. Keep the explicit
        // increment unchanged by shifting the trial by the same amount.
        if(cfg.commutingTransfer)
            matchDivergence(from,to,sources.data(),flux.data(),u.data(),includeTrial ? trial.data() : nullptr);
        std::swap(current,next);
        resize();
        ++changes;
    }
    void regrid(const mesh3d::DeviceMesh3D& mesh) {
        if(forest || surface) throw std::logic_error("use an external mesh solver for manual regridding");
        checkMesh(mesh);
        if(current.same(mesh.view.tree)) return;
        transferTo(mesh,false);
        prepare(true);
        projection.project(u.data());
        remapPressure=true;
        reconstruct(u.data());
    }
    void evaluate(const Vec<T>* stencil,bool advancing=true) {
        momentum.evaluate(current.view(),stencil,flux.data(),fluid.data(),
                          select<T>(cfg.viscosity),select<T>(cfg.wale),trial.data(),cfg.smoothUpwind);
        if(advancing && source) {
            source(current.view(),cfg,frame.data(),step.data(),trial.data());
            gpu::check(cudaGetLastError(),"DG acceleration");
        }
    }
    void advance(const T* spinOffset,const T* bendSpeed) {
        // Evaluate on the old grid. Extend the fluid-side tangential
        // polynomial before applying the new BDIM kernel to avoid
        // convolving the old wall profile twice. Keep the projected
        // normal component and the RT1 advector.
        evaluate(velocity());
        auto normalBase=corrected() ? unweighted() : nullptr;
        if(corrected()) u.swap(physical);
        predict<<<blocks(size()),threads>>>(size(),u.data(),cfg.dt,cfg.drive,trial.data(),
                                           normalBase,band.data());
        tick<<<1,1>>>(step.data(),control.data(),spinOffset,bendSpeed,cfg.dt);
        ++scheduled;
        // Receiving an action opts out until reset, even if its device
        // value is currently zero. No host read of the control is needed.
        if(spinOffset || bendSpeed) staticGeometry=false;
        if(!cfg.stationaryBoundary && !staticGeometry)
            setFrame(cfg.body,step.data(),cfg.dt,frame.data(),control.data());
        bool changed=false;
        bool adapt=!staticGeometry && cfg.adaptEvery && scheduled%cfg.adaptEvery==0;
        // Periodic windows must map the old world coordinates through
        // the new root offset. Keep that path in refineWake after pose.
        bool postWake=adapt && cfg.wakeTolerance>0;
#if __has_include(<Refinement3D.hpp>)
        if(postWake && cfg.immersed && !cfg.periodicSurface) {
            forest->queueWake(current.view(),u.data(),band.data(),cfg.wakeTolerance);
            postWake=false;
        }
#endif
        if(!staticGeometry) updateGeometry(adapt);
        if(adapt && (forest || surface)) {
            if(postWake)
                forest->refineWake(current.view(),u.data(),band.data(),cfg.wakeTolerance);
            auto leaves=forest ? forest->leaves() : surface->leaves();
            if(!current.same(leaves)) {
                transferTo(layout(),true);
                changed=true;
            }
        }
        if(!staticGeometry) prepare(changed,changed ? sources.data() : nullptr);
        constrain(first,Stage::Predictor);
        reconstruct(first.data());
        evaluate(corrected() ? physical.data() : first.data());
        predict<<<blocks(size()),threads>>>(size(),u.data(),cfg.dt,cfg.drive,trial.data());
        constrain(u,Stage::Corrector);
        combine<<<blocks(size()),threads>>>(size(),first.data(),u.data());
        remapPressure=false;
        reconstruct(u.data());
        gpu::check(cudaGetLastError(),"3D projected Heun");
    }
};

template<class T> Solver<T>::Solver(Options o,InitialLauncher<T> init,BoundaryLauncher<T> body)
    : impl_(std::make_unique<Impl>(o,init,body,nullptr)) {}
template<class T> Solver<T>::Solver(Options o,const mesh3d::DeviceMesh3D& mesh,
                                    InitialLauncher<T> init,BoundaryLauncher<T> body,
                                    WallLauncher<T> traction,WallProfile<T> profile,SourceLauncher<T> source)
    : impl_(std::make_unique<Impl>(o,init,body,&mesh)) {
    if((traction || profile) && !(o.stationaryBoundary && o.wallReconstruction))
        throw std::invalid_argument("traction correction needs a stationary reconstructed wall");
    impl_->traction=std::move(traction);
    impl_->source=source;
    if(profile) {
        impl_->profile=std::move(profile);
        impl_->reconstruct(impl_->u.data());
    }
}
template<class T> Solver<T>::Solver(Options o,const mesh::Geometry& wall,InitialLauncher<T> init,
                                    std::span<const double> spanMode,SurfaceDesign design)
    : impl_(std::make_unique<Impl>(o,init,nullptr,nullptr,&wall,spanMode,design)) {}
template<class T> Solver<T>::~Solver()=default;
template<class T> void Solver<T>::advance(int steps,const T* spinOffset,const T* bendSpeed) {
    if(steps<0 || steps>INT_MAX-impl_->scheduled) throw std::invalid_argument("invalid step count");
    if(spinOffset && impl_->cfg.stationaryBoundary)
        throw std::invalid_argument("cannot actuate a stationary wall");
    if(bendSpeed && (!impl_->surface || !impl_->surface->hasMode()))
        throw std::invalid_argument("bend control requires a spanwise mode");
    for(int i=0;i<steps;i++) impl_->advance(spinOffset,bendSpeed);
}
template<class T> void Solver<T>::reset() { impl_->reset(); }
template<class T> void Solver<T>::regrid(const mesh3d::DeviceMesh3D& mesh) { impl_->regrid(mesh); }
template<class T> Grid Solver<T>::grid() const { return impl_->current.view(); }
template<class T> const Vec<T>* Solver<T>::projected() const { return impl_->u.data(); }
template<class T> const Vec<T>* Solver<T>::velocity() const { return impl_->velocity(); }
template<class T> const Vec<T>* Solver<T>::transportFlux() const { return impl_->flux.data(); }
template<class T> const Boundary<T>* Solver<T>::boundary() const { return impl_->band.data(); }
template<class T> const double* Solver<T>::pressureImpulse() const {
    return reinterpret_cast<const double*>(impl_->projection.impulse());
}
template<class T> const double* Solver<T>::pressureTangent() const {
    if constexpr(std::is_same_v<T,Dual>) return reinterpret_cast<const double*>(impl_->projection.derivative());
    return nullptr;
}
template<class T> void Solver<T>::pressureField(T* out) const {
    const auto& p=impl_->projection;
    three::pressureField(grid(),p.impulse(),p.derivative(),impl_->cfg.dt,out);
}
template<class T> void Solver<T>::wallShear(WallSample<T>* out) const {
    if(!boundary()) throw std::logic_error("shear requires an immersed wall");
    shear(grid(),impl_->epsilon,impl_->resolution,boundary(),impl_->support.data(),
          impl_->unweighted(),select<T>(impl_->cfg.viscosity),out,impl_->cfg.probeGap,impl_->shift(),impl_->visible.data());
}
template<class T>
void Solver<T>::sample(const Point* coordinates,int count,Probe<T>* output) const {
    if(count<0 || (count>0 && (!coordinates || !output))) throw std::invalid_argument("invalid probes");
    if(!count) return;
    const auto& s=*impl_;
    sampleField(grid(),s.resolution,velocity(),s.support.data(),s.projection,s.cfg.dt,
                coordinates,count,output);
}
template<class T>
void Solver<T>::wallPressure(PressureTrace<T>* out) const {
    if(!out || !boundary()) throw std::invalid_argument("wall pressure requires a wall and device output");
    impl_->pressureOnWall(impl_->pressureData(),out);
}
template<class T>
void Solver<T>::sampleWallPressure(const PressureSite<T>* sites,int count,PressureTrace<T>* out) const {
    if(!sites || !out || count<=0 || !boundary())
        throw std::invalid_argument("pressure sites require an immersed wall and nonempty device buffers");
    if(impl_->remapPressure) {
        gpu::check(cudaMemsetAsync(out,0,size_t(count)*sizeof(*out)),"invalidate remap pressure");
        return;
    }
    pressureAtSites(impl_->pressureData(),sites,count,out);
}
template<class T>
void Solver<T>::sampleSurface(const SurfaceSite* sites,int count,SurfaceSample<T>* out) const {
    auto& s=*impl_;
    if(!s.surface || !s.cfg.immersed || count<=0 || !sites || !out)
        throw std::invalid_argument("surface probes require an imported mesh and nonempty device buffers");
    s.integration.observe(s.surface->facets(),s.pressureData(),s.unweighted(),s.traceMotion(),sites,count,out);
}
template<class T> SurfaceView<T> Solver<T>::surfaceLoad(SurfaceRule rule) const {
    auto& s=*impl_;
    if(!s.surface) throw std::logic_error("surface quadrature requires an imported triangle mesh");
    return s.integration.sample(s.surface->facets(),s.pressureData(),s.unweighted(),s.traceMotion(),rule);
}
template<class T> const Stress<T>* Solver<T>::stressField() const {
    auto& s=*impl_;
    return s.momentum.evaluateStress(grid(),velocity(),s.fluid.data(),
                                     select<T>(s.cfg.viscosity),select<T>(s.cfg.wale));
}
template<class T> const Load* Solver<T>::sampleLoad() {
    auto& s=*impl_;
    if(s.source) throw std::logic_error("periodic load assumes uniform body acceleration");
    return s.monitor.sampleLoad(grid(),projected(),s.custom && !s.cfg.membrane ? boundary() : nullptr,
        s.frame.data(),s.surface ? s.surface->referenceMoments() : nullptr,
        s.cfg,s.step.data(),s.projection.stats());
}
template<class T> const Report* Solver<T>::observe() {
    auto& s=*impl_;
    s.evaluate(velocity(),false);
    return s.monitor.collect(grid(),projected(),velocity(),transportFlux(),s.trial.data(),
        s.momentum.stress(),boundary(),s.cfg.dt,s.cfg.viscosity.v,s.step.data(),
        s.changes,s.projection.stats(),s.cfg.smoothUpwind);
}
template<class T> Report Solver<T>::report() {
    Report out;
    gpu::check(cudaMemcpy(&out,observe(),sizeof(out),cudaMemcpyDeviceToHost),"3D report");
    return out;
}
template<class T> void Solver<T>::writeVtu(const char* path) {
    if(!path || !*path) throw std::invalid_argument("missing VTU path");
    auto& s=*impl_;
    auto stress=stressField();
    auto data=s.pressureData();
    gpu::DeviceArray<PressureTrace<T>> traces;
    gpu::DeviceArray<WallSample<T>> samples;
    if(boundary()) {
        samples.resizeDiscard(s.size());
        wallShear(samples.data());
        traces.resizeDiscard(s.size());
        s.pressureOnWall(data,traces.data());
    }
    writeSnapshot<T>(path,{grid(),velocity(),projected(),transportFlux(),s.projection.impulse(),
        s.projection.derivative(),data.pressure,data.reference,stress,boundary(),samples.data(),traces.data(),
        s.cfg.dt,s.scheduled*s.cfg.dt,s.cfg.viscosity.v,s.epsilon,
        s.cfg.membrane ? membraneOffset(s.epsilon) : 0.,s.solidMobility,
        1./s.resolution,s.cfg.probeGap,s.shift(),s.sheetScale.data()});
}
template<class T> void Solver<T>::writeSurfaceVtu(const char* path) const {
    if(!path || !*path || !impl_->surface)
        throw std::invalid_argument("surface output requires an imported wall and a file path");
    auto& s=*impl_;
    writeSurfaceSnapshot(path,s.surface->facets(),s.surface->vertexCount(),surfaceLoad(),
                         s.frame.data(),s.scheduled*s.cfg.dt,s.cfg.dt,s.shift());
}
template class Solver<double>;
template class Solver<Dual>;
} // namespace arborflow::three
