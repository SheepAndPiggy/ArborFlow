#pragma once
#include "advance.cuh"
#include <optional>

namespace arborflow::three::sharp {

// Kinematics are in world coordinates. The physical field callbacks
// receive an untranslated material point X and time. They return world
// vectors: absolute velocity, its time derivative at fixed X and the
// physical body acceleration (no frame terms).
template<class T> struct Translation {
    Vec<T> position,velocity,acceleration;
};

template<class T> struct MovingView {
    Region<T> region;
    Space<T> space;
    const Vec<T>* relative;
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
template<class T,class Data>
__global__ void stages(octree::GridGeometry grid,Slab<T> reference,Data data,double t,double dt,
                       Translation<T>* poses,const Translation<T>* accepted,int* status) {
    int k=threadIdx.x;
    if(k>=3)return;
    auto state=data.pose(k==0?t:k==1?t+dt:t+.5*dt);
    poses[k]=state;
    T offset=dot(reference.normal,state.position);
    for(int d=0;d<3;d++) {
        T x=state.position[d],v=state.velocity[d],a=state.acceleration[d];
        if(accepted && !k) {
            T dx=x-accepted->position[d],dv=v-accepted->velocity[d];
            if(value(dx)!=0. || tangent(dx)!=0. || value(dv)!=0. || tangent(dv)!=0.)
                atomicOr(status,4);
        }
        if(!isfinite(value(x)+value(v)+value(a)) || !isfinite(tangent(x)+tangent(v)+tangent(a)))
            atomicOr(status,1);
        if(grid.isPeriodic(d) || (!value(x) && !value(v) && !value(a) &&
           !tangent(x) && !tangent(v) && !tangent(a)))continue;
        double lo=0.,hi=0.;
        for(int j=0;j<3;j++)if(j!=d) {
            double n=value(reference.normal[j]);
            lo+=n*(n>0.?grid.origin[j]:grid.upper[j]);
            hi+=n*(n>0.?grid.upper[j]:grid.origin[j]);
        }
        double n=value(reference.normal[d]);
        double below=hi+n*(n>0.?grid.origin[d]:grid.upper[d]);
        double above=lo+n*(n>0.?grid.upper[d]:grid.origin[d]);
        if(!(value(reference.cut[0]+offset)>below &&
             value(reference.cut[reference.layers]+offset)<above))atomicOr(status,2);
    }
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
template<class T> class TranslatingSlab {
    using Tree=octree::OcTreeDeviceView;
    using Patches=mesh3d::FacePatchView3D;
    struct Frame {
        SlabMesh<T> mesh;
        Aggregates<T> groups;
        ModalSpace<T> modes;
        Gradient<T> gradient;
        gpu::DeviceArray<T> cuts;
        gpu::DeviceArray<Translation<T>> origin{1};
        Region<T> region{};
        Coupling<T> op{};
        std::optional<Advance<T>> flow;
    };
public:
    // The rest cut array and current tree stay borrowed. If a mesh
    // update overwrites its previous arrays, call captureTree() first.
    TranslatingSlab(Slab<T> rest,Vec<T> tangent,int bulk,Transport<T> transport,
                    bool cubic,bool recovery)
        :rest_(rest),tangent_(tangent),bulk_(bulk),transport_(transport),
         cubic_(cubic),recovery_(recovery) {
        if(!rest.cut || rest.layers<1 || bulk<0 || bulk>=rest.layers)
            throw std::invalid_argument("invalid material layers");
    }
    template<class Data>
    void initialize(Tree tree,Patches patches,Data data,double t=0.) {
        sample(tree.grid,data,t,0.,true);
        auto& frame=frames_[1-active_];
        build(frame,tree,patches,nullptr);
        frame.flow->initialize(relative(frame,data,trial_.data(),t,t),t);
        accept(t);
        active_=1-active_;ready_=true;
    }
    template<class Data>
    void step(Data data,double dt) {
        requireState();
        if(!(dt>0.))throw std::invalid_argument("invalid moving time step");
        auto& a=frames_[active_];
        sample(a.region.tree.grid,data,time_,dt);
        a.flow->step(relative(a,data,trial_.data(),time_,time_+dt),time_,dt);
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
        b.flow->transfer(*a.flow,map,remap_,relative(b,data,b.origin.data(),time_,time_),time_);
        active_=1-active_;
        return map;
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
    const T* pressure(Data data,Loads<T>& loads,T mean=0.) {
        requireState();
        auto& f=frames_[active_];
        return f.flow->pressure(relative(f,data,current_.data(),time_,time_),time_,&loads,mean);
    }
    MovingView<T> view() const {
        requireState();
        auto& f=frames_[active_];
        return {f.region,f.op.space,f.flow->velocity(),f.origin.data(),current_.data()};
    }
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
        a.cuts.resizeDiscard(rest_.layers+1);
        copy(a.origin.data(),trial_.data());
        motion::posePlanes<<<blocks(rest_.layers+1),threads>>>(rest_,a.origin.data(),previous,
                                                            a.cuts.data(),delta_.data());
        Slab<T> slab{rest_.normal,a.cuts.data(),rest_.layers};
        a.region={tree,slab,a.mesh.build(tree,patches,slab)};
        auto part=a.groups.build(tree,slab,a.region.fluid);
        auto space=a.modes.build(part,slab,tangent_,bulk_,cubic_);
        a.op=a.gradient.build(space,recovery_);
        if(a.flow)a.flow->rebind(a.op,matrixWork_);
        else a.flow.emplace(a.op,transport_,true,&matrixWork_);
    }
    template<class Data>
    motion::Relative<T,Data> relative(Frame& f,Data data,const Translation<T>* poses,double first,double last) {
        return {data,f.op.space.frame,f.origin.data(),poses,first,last};
    }
    void accept(double t) {
        copy(current_.data(),trial_.data()+1);time_=t;
    }
    Slab<T> rest_;
    Vec<T> tangent_;
    int bulk_;
    Transport<T> transport_;
    bool cubic_,recovery_,ready_=false;
    int active_=0;
    double time_=0.;
    Frame frames_[2];
    MatrixWork matrixWork_;
    gpu::DeviceArray<Translation<T>> trial_{3},current_{1};
    gpu::DeviceArray<Vec<T>> delta_{1};
    gpu::DeviceArray<octree::MortonCode> codes_;
    gpu::DeviceArray<octree::Level> levels_;
    gpu::DeviceArray<int> status_{1};
    Overlaps<T> overlaps_;
    Remap<T> remap_;
};
} // namespace arborflow::three::sharp
