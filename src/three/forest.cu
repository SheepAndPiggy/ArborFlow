#include "forest.cuh"
#include <cub/device/device_select.cuh>
#if __has_include(<ArborMesh3D.hpp>)
#include <ArborMesh3D.hpp>
#else
#include <LocalPartition.cuh>
#include <Refit.cuh>
#endif
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <limits>

namespace arborflow::three {
namespace {
using Tree=octree::OcTreeDeviceView;

__global__ void pose(Body body, const int* step, double dt, Frame* frame, const ControlState* control) {
    double time=dt*(*step), omega=2*pi*body.frequency;
    double oscillation=sin(omega*time), speed=omega*cos(omega*time);
    Dual scale=exponential(body.stretch*oscillation);
    Dual x=body.origin.x+body.speed*time, y=body.origin.y+body.heave*oscillation;
    Dual angle=body.spin*time, spin=body.spin;
    Dual bend=body.bend*oscillation, bendRate=body.bend*speed;
    if(control) {
        angle=angle+control->angle;
        spin=spin+control->speed;
        bend=bend+control->bend;
        bendRate=bendRate+control->bendSpeed;
    }
    *frame={{x-floor(x.v),y-floor(y.v),body.origin.z-floor(body.origin.z)},
            {body.radius*scale,body.radius/scale,body.radius},
            {body.speed,body.heave*speed,0},
            cosine(angle),sine(angle),spin,body.stretch*speed,
            bend,bendRate,body.heave*(-omega*omega*oscillation),
            body.stretch*(-omega*omega*oscillation),body.bend*(-omega*omega*oscillation),
            control ? control->jump : 0.};
}

// Dyadic cube patches give a spatially ordered, fixed connectivity hierarchy.
// Only triangle coordinates and conservative ArborMesh boxes change per frame.
__global__ void hierarchy(int n, int* left, int* right, int* parents) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n-1) return;
    left[i]=2*i+1;
    right[i]=2*i+2;
    parents[2*i+1]=parents[2*i+2]=i;
    if(!i) parents[0]=-1;
}
__global__ void surfaceFrame(int n, int div, const Frame* state, surface::TriangleD* tri) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n) return;
    auto center=value(state->center), axes=value(state->axes);
    // A closed surface tangent to a non-dyadic face can otherwise be
    // rejected by the parent's SAT while its child accepts it. Enlarge
    // ONLY the refinement proxy by a roundoff guard in the unit box.
    for(int a=0;a<3;a++) axes[a]+=32*DBL_EPSILON;
    int patch=k/(2*div*div), face=patch%6, axis=face/2, image=patch/6;
    // Nearest periodic image in each direction, including crossed seams.
    for(int d=0;d<3;d++) if(image&(1<<d)) center[d]+=center[d]<0.5 ? 1 : -1;
    int i=0,j=0;
    for(int stride=1,bits=k/2;stride<div;stride*=2,bits/=4) {
        i+=(bits&1)*stride;
        j+=((bits>>1)&1)*stride;
    }
    double co=state->cosine.v, si=state->sine.v;
    for(int l=0;l<3;l++) {
        int corner=(k&1) ? (l==0 ? 1 : l==1 ? 3 : 2) : (l==2 ? 2 : l);
        Point p{};
        p[axis]=face%2 ? 1 : -1;
        p[tangential(axis,0)]=2.*(i+(corner&1))/div-1;
        p[tangential(axis,1)]=2.*(j+(corner>>1))/div-1;
        double r=1/sqrt(dot(p,p));
        auto* v=tri[k].v[l];
        v[0]=center.x+r*(co*axes.x*p.x-si*axes.y*p.y);
        v[1]=center.y+r*(si*axes.x*p.x+co*axes.y*p.y);
        v[2]=center.z+r*axes.z*p.z;
    }
}

__device__ unsigned across(Tree tree, const unsigned (&u)[3], unsigned size, int dir, int q=0) {
    unsigned p[3]={u[0],u[1],u[2]};
    int a=dir/2;
    unsigned length=tree.grid.unitCount[a];
    p[a]=(dir&1) ? (u[a]+size)%length : (u[a]+length-1)%length;
    if(q&1) p[tangential(a,0)]+=size/2;
    if(q&2) p[tangential(a,1)]+=size/2;
    return octree::findLeaf(tree.codes,tree.count,morton::encode(p[0],p[1],p[2]));
}

// ArborMesh balances interior faces. At periodic seams a fine leaf can
// still see a much coarser one. Fine leaves mark the opposite coarse
// leaf, so a hanging subface cannot be overlooked.
__global__ void periodicBalance(Tree tree, unsigned* words) {
    unsigned c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=tree.count || tree.levels[c]<3) return;
    unsigned u[3];
    morton::decode(tree.codes[c],u[0],u[1],u[2]);
    unsigned h=octree::cellUnits(tree.grid,tree.levels[c]);
    for(int a=0;a<3;a++) {
        if(u[a] && u[a]+h!=tree.grid.unitCount[a]) continue;
        unsigned id=across(tree,u,h,2*a+(u[a]!=0));
        if(tree.levels[id]+1<tree.levels[c])
            atomicOr(words+id/4,1u<<(8*(id%4)));
    }
}

__global__ void importGrid(mesh3d::DeviceMesh3D mesh, Cell* cells, Face* faces,
                           std::uint64_t* codes, std::uint8_t* levels,
                           std::uint8_t* flags, unsigned* invalid,int* mortars,int maxLevel) {
    unsigned c=blockIdx.x*blockDim.x+threadIdx.x;
    auto tree=mesh.view.tree;
    if(c>=tree.count) return;
    if(maxLevel && tree.levels[c]>maxLevel) atomicOr(invalid,16u);
    auto box=octree::cellBox(tree.grid,tree.codes[c],tree.levels[c]);
    auto h=octree::longestEdge(tree.grid,tree.codes[c],tree.levels[c]);
    cells[c]={{box.lo[0],box.lo[1],box.lo[2]},h};
    codes[c]=tree.codes[c];
    levels[c]=tree.levels[c];
    flags[c]=tree.flags ? tree.flags[c] : 0;
    unsigned u[3];
    morton::decode(tree.codes[c],u[0],u[1],u[2]);
    unsigned size=octree::cellUnits(tree.grid,tree.levels[c]);
    constexpr int sides[6]={4,2,1,3,0,5};
    for(int f=0;f<6;f++) {
        int axis=f/2;
        Face face{{-1,-1,-1,-1},-1,-1};
        auto adj=mesh.adjacent(c,sides[f]);
        bool periodic=adj.boundary==mesh3d::Boundary::Domain;
        unsigned first=periodic ? across(tree,u,size,f) : adj.cells[0].cell;
        if(first>=tree.count) { atomicOr(invalid,1u); continue; }
        int delta=int(tree.levels[first])-int(tree.levels[c]);
        if(delta>1 || delta< -1) { atomicOr(invalid,periodic ? 32u : 2u); continue; }
        if(delta>0) face.piece=4;
        if(delta<0) face.piece=(u[tangential(axis,0)]/size%2)+2*(u[tangential(axis,1)]/size%2);
        if(!periodic && adj.count!=unsigned(face.count())) atomicOr(invalid,4u);
        for(int q=0;q<face.count();q++) {
            unsigned id=periodic ? across(tree,u,size,f,q) : adj.cells[q].cell;
            if(id>=tree.count || int(tree.levels[id])!=int(tree.levels[c])+delta)
                atomicOr(invalid,periodic ? 32u : 8u);
            else face.neighbor[q]=int(id);
        }
        if(face.piece==4) {
            face.mortar=atomicAdd(invalid+1,1u);
            mortars[face.mortar]=6*c+f;
        }
        faces[6*c+f]=face;
    }
}
__global__ void fineMortars(int count,const int* mortars,Face* faces) {
    int m=blockIdx.x*blockDim.x+threadIdx.x;
    if(m>=count) return;
    int f=mortars[m];
    for(int q=0;q<4;q++)
        faces[6*faces[f].neighbor[q]+(f%6^1)].mortar=m;
}
// Index with twice the Morton lattice resolution so even the midpoint
// of a finest cell is exact. Only share points representable by the
// positive-side leaf. A hanging point can instead be its own owner.
__device__ int owner(Tree tree,int k) {
    int c=k/27,l=k%27;
    if(l%3<2 && l/3%3<2 && l/9<2) return k;
    unsigned u[3],x[3];
    morton::decode(tree.codes[c],u[0],u[1],u[2]);
    auto span=octree::cellUnits(tree.grid,tree.levels[c]);
    for(int a=0;a<3;a++) {
        u[a]=2*u[a]+span*coordinate(l,a);
        x[a]=min(u[a]/2,tree.grid.unitCount[a]-1);
    }
    auto j=octree::findLeaf(tree.codes,tree.count,morton::encode(x[0],x[1],x[2]));
    if(j==unsigned(c)) return k;
    morton::decode(tree.codes[j],x[0],x[1],x[2]);
    span=octree::cellUnits(tree.grid,tree.levels[j]);
    int id=27*j;
    for(int a=0;a<3;a++) {
        auto d=u[a]-2*x[a];
        if(d%span || d>2*span) return k;
        id+=stride(a)*(d/span);
    }
    return id;
}
__global__ void indexPoints(Tree tree,int* reps,int* next) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=tree.count*nodes) return;
    int first=owner(tree,k);
    reps[k]=first==k ? k : -1;
    if(first!=k) next[k]=atomicExch(next+first,k);
}
struct Representative {
    __device__ bool operator()(int k) const { return k>=0; }
};
__global__ void changed(Tree tree, Grid previous, unsigned* result) {
    unsigned c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<tree.count && (tree.codes[c]!=previous.codes[c] || tree.levels[c]!=previous.levels[c]))
        atomicOr(result,1u);
}
}

void setFrame(Body body, const int* step, double dt, Frame* frame, const ControlState* control) {
    pose<<<1,1>>>(body,step,dt,frame,control);
    gpu::check(cudaGetLastError(),"octree pose");
}

Grid Topology::view() const {
    return {int(cells_.size()),cells_.data(),faces_.data(),codes_.data(),levels_.data(),flags_.data(),unitLevel_,roots_,
            mortars_.data(),mortarCount_,locations_ ? representatives_.data() : nullptr,
            locations_ ? nextTrace_.data() : nullptr,locations_ ? locations_ : int(cells_.size())*nodes,spanRoots_};
}
void Topology::check(const mesh3d::DeviceMesh3D& mesh) {
    auto tree=mesh.view.tree;
    const auto& g=tree.grid;
    if(!tree.count || !g.rootCount[0] || !g.unitLevel || !mesh.neighbors || mesh.view.active || mesh.view.nearCount || g.overset ||
       mesh.cellCount()!=tree.count || !tree.codes || !tree.levels)
        throw std::invalid_argument("expected a complete IBM octree with device neighbors");
    if(tree.count>unsigned(std::numeric_limits<int>::max()/81))
        throw std::length_error("too many DG cells");
    for(int a=0;a<3;a++) {
        if(g.origin[a]!=0 || !g.rootCount[a] || g.rootCount[a]>g.rootCount[0] ||
           (a!=2 && g.rootCount[a]!=g.rootCount[0]) ||
           g.rootSize[a]!=(double(g.rootCount[a])/g.rootCount[0])/g.rootCount[a])
            throw std::invalid_argument("expected cubic roots in a 1 x 1 x Lz periodic box");
    }
}
void Topology::assign(mesh3d::DeviceMesh3D mesh,bool indexGeometry,int maxLevel) {
    check(mesh);
    auto tree=mesh.view.tree;
    const auto& g=tree.grid;
    unitLevel_=g.unitLevel;
    roots_=g.rootCount[0];
    spanRoots_=g.rootCount[2];
    cells_.resizeDiscard(tree.count);
    faces_.resizeDiscard(6*tree.count);
    codes_.resizeDiscard(tree.count);
    levels_.resizeDiscard(tree.count);
    flags_.resizeDiscard(tree.count);
    mortars_.resizeDiscard(6*tree.count);
    invalid_.fillBytes(0);
    importGrid<<<blocks(tree.count),threads>>>(mesh,cells_.data(),faces_.data(),codes_.data(),
                                                levels_.data(),flags_.data(),invalid_.data(),mortars_.data(),maxLevel);
    gpu::check(cudaGetLastError(),"ArborMesh face import");
    if(indexGeometry) {
        int n=tree.count*nodes;
        // Stable selection preserves the generator's Morton leaf order.
        // Nearby threads then traverse nearby BVH boxes and DG stencils.
        representatives_.resizeDiscard(n);
        size_t bytes=0;
        gpu::check(cub::DeviceSelect::If(nullptr,bytes,representatives_.data(),invalid_.data()+2,
                                         n,Representative{}),"size representative compaction");
        selection_.resizeDiscard(bytes);
        nextTrace_.resizeDiscard(n);
        nextTrace_.fillBytes(0xff);
        indexPoints<<<blocks(n),threads>>>(tree,representatives_.data(),nextTrace_.data());
        gpu::check(cub::DeviceSelect::If(selection_.data(),bytes,representatives_.data(),
                                         invalid_.data()+2,n,Representative{}),"compact representative IDs");
        gpu::check(cudaGetLastError(),"index coincident geometry");
    }
    auto status=invalid_.download();
    locations_=status[2];
    if(status[0]&16) throw std::invalid_argument("grid.level is below the supplied mesh depth");
    if(status[0]==32) throw PeriodicImbalance();
    if(status[0]) throw std::invalid_argument("unbalanced or incomplete octree face");
    mortarCount_=int(status[1]);
    if(mortarCount_) {
        fineMortars<<<blocks(mortarCount_),threads>>>(mortarCount_,mortars_.data(),faces_.data());
        gpu::check(cudaGetLastError(),"attach fine mortar IDs");
    }
}
bool Topology::same(Tree tree) {
    if(tree.count!=cells_.size() || tree.grid.unitLevel!=unitLevel_ || tree.grid.rootCount[0]!=roots_ ||
       tree.grid.rootCount[2]!=spanRoots_) return false;
    invalid_.fillBytes(0);
    changed<<<blocks(tree.count),threads>>>(tree,view(),invalid_.data());
    gpu::check(cudaGetLastError(),"compare octrees");
    if(invalid_.download()[0]) return false;
    if(tree.flags) gpu::check(cudaMemcpyAsync(flags_.data(),tree.flags,tree.count,cudaMemcpyDeviceToDevice),
                               "refresh CUT flags");
    return true;
}

Forest::Forest(GridOptions options) : options_(options), divisions_(8) {
    if(options.roots<2 || options.roots>256 || options.level<1 || options.level>12 ||
       options.zRoots()<1 || options.zRoots()>options.roots)
        throw std::invalid_argument("invalid octree resolution");
    roots();
    if(tree_.grid().rootCount[0]!=unsigned(options.roots) ||
       tree_.grid().rootCount[2]!=unsigned(options.zRoots()) || options.level>int(tree_.grid().unitLevel))
        throw std::invalid_argument("unrepresentable octree");
    int resolution=options.roots<<(options.level-1);
    while(divisions_<64 && divisions_*divisions_<resolution) divisions_*=2;
}
void Forest::roots() {
    window_.clear();
    double h=std::nextafter(1./options_.roots,0.);
    tree_.buildBaseGrid({{0,0,0},{1,1,options_.span()}},{h,h,h});
}
void Forest::update(const Frame* frame) {
    int n=8*6*2*divisions_*divisions_;
    if(triangles_.empty()) triangles_.resizeDiscard(n);
    surfaceFrame<<<blocks(n),threads>>>(n,divisions_,frame,triangles_.data());
    gpu::check(cudaGetLastError(),"moving refinement surface");
    update(std::span<const surface::TriangleD>{triangles_.data(),triangles_.size()});
}
void Forest::update(std::span<const surface::TriangleD> triangles) {
    if(triangles.size()<2 || triangles.size()>std::numeric_limits<int>::max()/2)
        throw std::invalid_argument("invalid refinement proxy count");
    int n=int(triangles.size());
    if(left_.size()!=triangles.size()-1) {
        boxes_.resizeDiscard(2*n-1);
        left_.resizeDiscard(n-1);
        right_.resizeDiscard(n-1);
        parents_.resizeDiscard(2*n-1);
        arrivals_.resizeDiscard(n-1);
        hierarchy<<<blocks(n),threads>>>(n,left_.data(),right_.data(),parents_.data());
    }
    surface::LbvhView bvh{boxes_.data(),left_.data(),right_.data(),triangles.data(),nullptr,nullptr,n};
    surface::refitTriangles(bvh,parents_.data(),arrivals_.data(),boxes_.data());
    update(bvh);
}
void Forest::protectWall(double radius) {
#ifdef ARBORFLOW_DISTANCE_BAND
    octree::DistanceBand3D band{radius,radius,unsigned(options_.level)};
    requests_.setBands({&band,1});
    protecting_=true;
#else
    (void)radius;
    throw std::invalid_argument("wall band requires ArborMesh with DistanceBand3D");
#endif
}
void Forest::update(surface::LbvhView surface,const Frame* periodic) {
    if(periodic && options_.zRoots()!=options_.roots)
        throw std::invalid_argument("moving windows require a full unit box");
    if(periodic) surface=window_.center(surface,periodic,options_.roots);
    else window_.clear();
#if __has_include(<Refinement3D.hpp>)
    if(wakeQueued_ || protecting_) {
        adaptive_.update(tree_,surface,options_.level,options_.layers,requests_);
        if(wakeQueued_) {
            requests_.clearLeafTargets();
            wakeQueued_=false;
        }
    } else
#endif
        adaptive_.update(tree_,surface,options_.level,options_.layers);
    balanceSeams();
}
void Forest::balanceSeams() {
    for(;;) {
        auto tree=tree_.deviceView();
        marks_.resizeDiscard((tree.count+3)/4);
        marks_.fillBytes(0);
        periodicBalance<<<blocks(tree.count),threads>>>(tree,marks_.data());
        gpu::check(cudaGetLastError(),"periodic balance");
        if(!tree_.splitLeaves(reinterpret_cast<const std::uint8_t*>(marks_.data()))) break;
        tree_.balance();
    }
}
mesh3d::DeviceMesh3D Forest::mesh() {
    auto tree=leaves();
#if __has_include(<ArborMesh3D.hpp>)
    return mesh3d::ibmMesh(tree,neighbors_);
#else
    octree::LocalPartition::indexFaces(tree,neighbors_);
    mesh3d::DeviceMesh3D mesh;
    mesh.view.tree=tree;
    mesh.view.backgroundCount=tree.count;
    mesh.neighbors=neighbors_.data();
    return mesh;
#endif
}
} // namespace arborflow::three
