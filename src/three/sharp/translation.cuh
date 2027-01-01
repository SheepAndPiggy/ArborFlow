#pragma once
#include "tip_advance.cuh"
#include <optional>
#include <type_traits>

namespace arborflow::three::sharp {

// Kinematics are in world coordinates. The physical field callbacks
// receive an untranslated material point X and time. They return world
// vectors: absolute velocity, its time derivative at fixed X and the
// physical body acceleration (no frame terms).
template<class T> struct Translation {
    Vec<T> position,velocity,acceleration;
};

template<class T> struct PlateLayers {
    Slab<T> layers;
    Plate<T> plate;
};

template<class T> struct TipLayers : PlateLayers<T> {
    int direction;
    T radius;
};

template<class T,class Field=const Vec<T>*> struct MovingView {
    Region<T> region;
    Space<T> space;
    Field relative;
    const Translation<T> *origin,*current;
    __device__ Vec<T> position(Vec<T> atCut) const {
        return atCut+(current->position-origin->position);
    }
    __device__ Vec<T> velocity(Vec<T> local) const {
        return current->velocity+space.frame->world(local);
    }
};

namespace motion {
template<class T,class Data>
struct Relative {
    Data data;
    const Axes<T>* axes;
    const Translation<T> *anchor,*poses;
    double start,end;
    __device__ Vec<T> material(Vec<T> x) const {
        return axes->world(x)-anchor->position;
    }
    __device__ const Translation<T>& at(double t) const {
        return poses[t==start ? 0:t==end ? 1:2];
    }
    __device__ Vec<T> velocity(Vec<T> x,double t) const {
        return axes->project(data.velocity(material(x),t)-at(t).velocity);
    }
    __device__ Vec<T> rate(Vec<T> x,double t) const {
        return axes->project(data.rate(material(x),t)-at(t).acceleration);
    }
    __device__ Vec<T> force(Vec<T> x,double t) const {
        return axes->project(data.force(material(x),t)-at(t).acceleration);
    }
};

// Sliding a side across a fixed exterior would require open-boundary
// extension data. For a nonperiodic direction of motion require both
// end planes of the box to be strictly outside the material slab.
template<class T>
__device__ bool contained(const octree::GridGeometry& grid,const Slab<T>& reference,
                          const Translation<T>& state,int d) {
    T x=state.position[d],v=state.velocity[d],a=state.acceleration[d];
    if(grid.isPeriodic(d) || (!value(x) && !value(v) && !value(a) &&
       !tangent(x) && !tangent(v) && !tangent(a)))return true;
    double lo=0.,hi=0.;
    for(int j=0;j<3;j++)if(j!=d) {
        double n=value(reference.normal[j]);
        lo+=n*(n>0.?grid.origin[j]:grid.upper[j]);
        hi+=n*(n>0.?grid.upper[j]:grid.origin[j]);
    }
    double n=value(reference.normal[d]);
    double below=hi+n*(n>0.?grid.origin[d]:grid.upper[d]);
    double above=lo+n*(n>0.?grid.upper[d]:grid.origin[d]);
    T offset=dot(reference.normal,state.position);
    return value(reference.cut[0]+offset)>below && value(reference.cut[reference.layers]+offset)<above;
}

template<class T>
__device__ bool contained(const octree::GridGeometry& grid,const Rings<T>& reference,
                          const Translation<T>& state,int d) {
    if(d==reference.axis)return grid.isPeriodic(d);
    double c=value(reference.centre[d]+state.position[d]);
    double r=value(reference.radius[reference.layers]);
    return !grid.isPeriodic(d) && c-r>grid.origin[d] && c+r<grid.upper[d];
}

// A displacement is allowed along periodic directions only. A normal
// translation may cross interior leaves but not the periodic seam or
// move an artificial layer into it. The chord is stationary in its axis.
template<class T>
__device__ bool contained(const octree::GridGeometry& g,const PlateLayers<T>& reference,
                          const Translation<T>& state,int d) {
    const auto& s=reference.layers;
    if(!g.isPeriodic(d)) {
        T x=state.position[d],v=state.velocity[d],a=state.acceleration[d];
        return !value(x) && !value(v) && !value(a) && !tangent(x) && !tangent(v) && !tangent(a);
    }
    double n=value(s.normal[d]);
    if(!n)return true;
    T shift=dot(s.normal,state.position);
    double lo=n>0.?g.origin[d]:-g.upper[d],hi=n>0.?g.upper[d]:-g.origin[d];
    return value(s.cut[0]+shift)<lo && value(s.cut[1]+shift)>lo &&
           value(s.cut[s.layers-1]+shift)<hi && value(s.cut[s.layers]+shift)>hi;
}

template<class T,class Shape,class Data>
__global__ void stages(octree::GridGeometry grid,Shape reference,Data data,double t,double dt,
                       Translation<T>* poses,const Translation<T>* accepted,int* status) {
    int k=threadIdx.x;
    if(k>=3)return;
    auto state=data.pose(k==0?t:k==1?t+dt:t+.5*dt);
    poses[k]=state;
    for(int d=0;d<3;d++) {
        T x=state.position[d],v=state.velocity[d],a=state.acceleration[d];
        if(accepted && !k) {
            T dx=x-accepted->position[d],dv=v-accepted->velocity[d];
            if(value(dx)!=0. || tangent(dx)!=0. || value(dv)!=0. || tangent(dv)!=0.)
                atomicOr(status,4);
        }
        if(!isfinite(value(x)+value(v)+value(a)) || !isfinite(tangent(x)+tangent(v)+tangent(a)))
            atomicOr(status,1);
        if(!contained(grid,reference,state,d))atomicOr(status,2);
        if constexpr(std::is_same_v<Shape,TipLayers<T>>) {
            auto& s=reference.layers;
            double n=value(s.normal[d]);
            if(grid.isPeriodic(d) && n!=0.) {
                T height=s.cut[reference.plate.plane]+dot(s.normal,state.position);
                double x=n*value(height),r=value(reference.radius);
                if(!(x-r>grid.origin[d] && x+r<grid.upper[d]))atomicOr(status,2);
            }
        }
    }
}

template<class T>
__global__ void poseRings(Rings<T> rest,const Translation<T>* pose,const Translation<T>* previous,
                          Vec<T>* centre,Vec<T>* shift) {
    *centre=rest.centre+pose->position;
    if(previous)*shift=pose->position-previous->position;
}

template<class T>
__global__ void posePlanes(Slab<T> rest,const Translation<T>* pose,const Translation<T>* previous,
                           T* cuts,Vec<T>* shift) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<=rest.layers)cuts[k]=rest.cut[k]+dot(rest.normal,pose->position);
    if(!k && previous)*shift=pose->position-previous->position;
}
} // namespace motion

// Fully translating reference system. Rezone only when the background
// or cut configuration must be refreshed. Each accepted state remains
// usable until the entire successor, including transfer, has succeeded.
template<class T,class Shape> class TranslatingLayers {
    static constexpr bool curved=std::is_same_v<Shape,Rings<T>>;
    static constexpr bool tip=std::is_same_v<Shape,TipLayers<T>>;
    static constexpr bool plate=tip || std::is_same_v<Shape,PlateLayers<T>>;
    using Tree=octree::OcTreeDeviceView;
    using Patches=mesh3d::FacePatchView3D;
    struct Frame {
        std::conditional_t<curved,RingMesh<T>,std::conditional_t<plate,PlateMesh<T>,SlabMesh<T>>> mesh;
        gpu::DeviceArray<Vec<T>> centre;
        Aggregates<T> groups;
        ModalSpace<T> modes;
        Gradient<T> gradient;
        gpu::DeviceArray<T> cuts;
        gpu::DeviceArray<Translation<T>> origin{1};
        Region<T> region{};
        Coupling<T> op{};
        std::optional<std::conditional_t<tip,TipAdvance<T>,Advance<T>>> flow;
    };
public:
    // The rest cut array and current tree stay borrowed. If a mesh
    // update overwrites its previous arrays, call captureTree() first.
    TranslatingLayers(Slab<T> rest,Vec<T> tangent,int bulk,Transport<T> transport,
                      bool cubic,bool recovery) requires (!curved && !plate)
        :rest_(rest),tangent_(tangent),bulk_(bulk),transport_(transport),
         enriched_(cubic),recovery_(recovery) {
        if(!rest.cut || rest.layers<1 || bulk<0 || bulk>=rest.layers)
            throw std::invalid_argument("invalid material layers");
    }
    TranslatingLayers(Shape rest,Transport<T> transport,bool cubic,bool recovery,
                      double support=tip?.45:.2) requires plate
        :rest_(rest),tangent_(rest.plate.tangent),bulk_(0),transport_(transport),
         enriched_(cubic),recovery_(recovery),support_(support) {
        if(!rest.layers.cut || rest.layers.layers<3 || rest.plate.plane<1 ||
           rest.plate.plane>=rest.layers.layers || !(support>=0. && support<=1.))
            throw std::invalid_argument("invalid finite plate reference");
        if constexpr(tip) {
            if(Dual(transport.cw).v!=0. || Dual(transport.cw).d!=0. ||
               transport.form!=Diffusion::Symmetric || transport.penalty!=Penalty::Area)
                throw std::invalid_argument("tip modes require constant symmetric diffusion");
        }
    }
    TranslatingLayers(Rings<T> rest,int bulk,Transport<T> transport,bool rotating,bool recovery,
                      double support=.2,RingBand band=RingBand::Quadratic) requires curved
        :rest_(rest),bulk_(bulk),transport_(transport),enriched_(rotating),
         recovery_(recovery),support_(support),band_(band) {
        if(!rest.radius || rest.layers<2 || rest.axis<0 || rest.axis>2 || rest.outlet!=-1 ||
           rest.deviceCentre || bulk<0 || bulk>=rest.layers || !(support>=0. && support<=1.))
            throw std::invalid_argument("expected a closed material annulus");
    }
    // Preview on the device before changing the tree. If the active
    // background will be overwritten, captureTree() before splitting.
    template<class Data>
    const std::uint8_t* markDisconnected(Tree tree,Data data,double t) requires curved {
        sample(tree.grid,data,t,0.,true);
        preview_.resizeDiscard(1);
        motion::poseRings<T><<<1,1>>>(rest_,trial_.data(),nullptr,preview_.data(),nullptr);
        auto r=rest_;
        r.deviceCentre=preview_.data();
        return frames_[1-active_].mesh.markDisconnected(tree,r);
    }
    template<class Data>
    void initialize(Tree tree,Patches patches,Data data,double t=0.) {
        sample(tree.grid,data,t,0.,true);
        auto& frame=frames_[1-active_];
        build(frame,tree,patches,nullptr);
        auto input=relative(frame,data,trial_.data(),t,t);
        if constexpr(tip)frame.flow->initialize(input,t);
        else frame.flow->initialize(input,t,fit_);
        accept(t);
        active_=1-active_;ready_=true;
    }
    template<class Data>
    void step(Data data,double dt) {
        requireState();
        if(!(dt>0.))throw std::invalid_argument("invalid moving time step");
        auto& a=frames_[active_];
        sample(a.region.tree.grid,data,time_,dt);
        auto input=relative(a,data,trial_.data(),time_,time_+dt);
        if constexpr(tip)a.flow->step(input,dt);
        else a.flow->step(input,time_,dt);
        accept(time_+dt);
    }
    template<class Data>
    Overlay<T> rezone(Tree tree,Patches patches,Data data) {
        requireState();
        auto& a=frames_[active_];
        auto& b=frames_[1-active_];
        sample(tree.grid,data,time_,0.);
        build(b,tree,patches,a.origin.data());
        auto map=overlaps_.buildDevice(a.region,b.region,delta_.data());
        auto input=relative(b,data,b.origin.data(),time_,time_);
        if constexpr(tip)b.flow->transfer(*a.flow,map,remap_,input);
        else b.flow->transfer(*a.flow,map,remap_,input,time_,fit_);
        active_=1-active_;
        return map;
    }
    void setTransferFit(TransferFit fit) requires curved {
        if(fit==TransferFit::WallGradient && !enriched_)
            throw std::invalid_argument("wall-gradient transfer requires a rotating basis");
        fit_=fit;
    }
    // A source snapshot contains only the old geometry needed for
    // overlap enumeration. The field and physical cut data stay resident.
    void captureTree() {
        requireState();
        auto& tree=frames_[active_].region.tree;
        if(tree.codes==codes_.data())return;
        codes_.resizeDiscard(tree.count);levels_.resizeDiscard(tree.count);
        copy(codes_.data(),tree.codes,tree.count);
        copy(levels_.data(),tree.levels,tree.count);
        tree.codes=codes_.data();tree.levels=levels_.data();
        tree.flags=nullptr;tree.zones=nullptr;
    }
    template<class Data>
    const T* pressure(Data data,Loads<T>& loads,T mean=0.) requires (!tip) {
        requireState();
        auto& f=frames_[active_];
        return f.flow->pressure(relative(f,data,current_.data(),time_,time_),time_,&loads,mean);
    }
    template<class Data>
    const Vec<T>* wall(Data data) requires tip {
        requireState();
        auto& f=frames_[active_];
        return f.flow->wall(relative(f,data,current_.data(),time_,time_));
    }
    const T* energy() requires tip {
        requireState();
        return frames_[active_].flow->energy();
    }
    auto view() const {
        requireState();
        auto& f=frames_[active_];
        if constexpr(tip)
            return MovingView<T,TipView<T>>{f.region,f.op.space,f.flow->view(),f.origin.data(),current_.data()};
        else return MovingView<T>{f.region,f.op.space,f.flow->velocity(),f.origin.data(),current_.data()};
    }
    Coupling<T> coupling() const {
        requireState();
        return frames_[active_].op;
    }
    const Exchange<T>* exchanges() const requires (!tip) {
        requireState();
        return frames_[active_].flow->exchanges();
    }
    // Remap acts on the regular part. For enriched flows use energy()
    // on the two frames for a comparison including the common lift.
    const TransferReport<T>* report() const {return remap_.report();}
    double time() const {return time_;}
private:
    void requireState() const {
        if(!ready_)throw std::logic_error("initialize translating flow first");
    }
    template<class V>
    static void copy(V* out,const V* in,std::size_t n=1) {
        gpu::check(cudaMemcpyAsync(out,in,n*sizeof(V),cudaMemcpyDeviceToDevice),"transfer motion geometry");
    }
    template<class Data>
    void sample(octree::GridGeometry grid,Data data,double t,double dt,bool initial=false) {
        if(!std::isfinite(t+dt))throw std::invalid_argument("invalid motion time");
        status_.fillBytes(0);
        auto accepted=initial ? nullptr:current_.data();
        motion::stages<<<1,32>>>(grid,rest_,data,t,dt,trial_.data(),accepted,status_.data());
        auto flags=status_.download()[0];
        if(flags&4)throw std::invalid_argument("discontinuous position or wall velocity");
        if(flags)throw std::invalid_argument("translation is not contained or finite");
    }
    void build(Frame& a,Tree tree,Patches patches,const Translation<T>* previous) {
        copy(a.origin.data(),trial_.data());
        Space<T> space;
        if constexpr(curved) {
            a.centre.resizeDiscard(1);
            motion::poseRings<<<1,1>>>(rest_,a.origin.data(),previous,a.centre.data(),delta_.data());
            auto rings=rest_;
            rings.deviceCentre=a.centre.data();
            a.region={tree,{},a.mesh.build(tree,patches,rings),rings};
            auto part=a.groups.build(tree,rings,a.region.fluid,support_);
            space=a.modes.build(part,rings,bulk_,enriched_,band_);
        } else {
            Slab<T> slab;
            if constexpr(plate)slab=rest_.layers;
            else slab=rest_;
            a.cuts.resizeDiscard(slab.layers+1);
            motion::posePlanes<<<blocks(slab.layers+1),threads>>>(slab,a.origin.data(),previous,
                                                                   a.cuts.data(),delta_.data());
            slab.cut=a.cuts.data();
            if constexpr(plate)a.region={tree,slab,a.mesh.build(tree,patches,slab,rest_.plate),{},rest_.plate};
            else a.region={tree,slab,a.mesh.build(tree,patches,slab)};
            auto part=a.groups.build(tree,slab,a.region.fluid,support_);
            space=a.modes.build(part,slab,tangent_,bulk_,enriched_);
        }
        a.op=a.gradient.build(space,recovery_);
        if constexpr(tip) {
            T end=rest_.direction>0?rest_.plate.end:rest_.plate.begin;
            Tip<T> mode{end,0.,rest_.radius,rest_.direction,a.cuts.data()+rest_.plate.plane};
            a.flow.emplace(a.op,tree.grid,mode,transport_.viscosity);
            a.flow->enablePressurePrediction();
        } else if(a.flow)a.flow->rebind(a.op,matrixWork_);
        else a.flow.emplace(a.op,transport_,true,&matrixWork_);
    }
    template<class Data>
    motion::Relative<T,Data> relative(Frame& f,Data data,const Translation<T>* poses,double first,double last) {
        return {data,f.op.space.frame,f.origin.data(),poses,first,last};
    }
    void accept(double t) {
        copy(current_.data(),trial_.data()+1);time_=t;
    }
    Shape rest_;
    Vec<T> tangent_{};
    int bulk_;
    Transport<T> transport_;
    bool enriched_,recovery_,ready_=false;
    double support_=.2;
    RingBand band_=RingBand::Quadratic;
    TransferFit fit_=TransferFit::Mass;
    int active_=0;
    double time_=0.;
    Frame frames_[2];
    MatrixWork matrixWork_;
    gpu::DeviceArray<Translation<T>> trial_{3},current_{1};
    gpu::DeviceArray<Vec<T>> delta_{1},preview_;
    gpu::DeviceArray<octree::MortonCode> codes_;
    gpu::DeviceArray<octree::Level> levels_;
    gpu::DeviceArray<int> status_{1};
    Overlaps<T> overlaps_;
    Remap<T> remap_;
};

template<class T> using TranslatingSlab=TranslatingLayers<T,Slab<T>>;
template<class T> using TranslatingPlate=TranslatingLayers<T,PlateLayers<T>>;
template<class T> using TranslatingTip=TranslatingLayers<T,TipLayers<T>>;
template<class T> using TranslatingRings=TranslatingLayers<T,Rings<T>>;
} // namespace arborflow::three::sharp
