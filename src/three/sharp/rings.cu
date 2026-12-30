#include "ring_clip.cuh"
#include <cub/device/device_scan.cuh>
#include <climits>
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
using Tree=octree::OcTreeDeviceView;
using Table=mesh3d::FacePatchView3D;

__device__ surface::BoxD bounds(Tree tree,int i) {
    return octree::cellBox(tree.grid,tree.codes[i],tree.levels[i]);
}

template<class T>
__global__ void validate(octree::GridGeometry g,Rings<T> r,int* status) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>r.layers)return;
    T s=r.radius[i];
    if(!(value(s)>0.) || !isfinite(value(s)) || !isfinite(tangent(s)) ||
       (i && !(value(r.radius[i-1])<value(s))))atomicOr(status,1);
    if(!i) {
        double far2=0.;
        for(int d=0;d<3;d++)if(d!=r.axis) {
            T c=r.centreAtCut()[d];
            double outer=value(r.radius[r.layers-(r.outlet>=0)]);
            if(!isfinite(tangent(c)) || g.isPeriodic(d) ||
               !(value(c)-outer>g.origin[d] && value(c)+outer<g.upper[d]))atomicOr(status,1);
            double h=fmax(value(c)-g.origin[d],g.upper[d]-value(c));
            far2+=h*h;
        }
        if(r.outlet>=0 && !(value(r.radius[r.layers])>sqrt(far2)))atomicOr(status,1);
    }
}

// Binary search in squared radii avoids a zero-distance square root
// when the centre line passes through a leaf.
template<class T>
__device__ int lower(Rings<T> r,double h,bool strict,int* status) {
    int a=0,b=r.layers+1;
    while(a<b) {
        int m=(a+b)/2;
        double s=value(r.radius[m]);
        double d=h-s*s;
        if(fabs(d)<=radial::fuzz(h,s*s)) {d=0.;atomicExch(status+1,1);}
        if(d>0. || (strict && d==0.))a=m+1;
        else b=m;
    }
    return a;
}

template<class T>
__global__ void mark(Tree tree,Rings<T> r,std::uint8_t* mask,int* status) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=tree.count)return;
    mask[i]=0;
    radial::Rect<T> rect(bounds(tree,i),r);
    // Inside one quadrant radius is monotone in both coordinates.
    // Only leaves straddling a coordinate line can split a radial layer.
    if(!(value(rect.x0)<0. && value(rect.x1)>0.) &&
       !(value(rect.y0)<0. && value(rect.y1)>0.))return;
    int first=max(0,lower(r,rect.near2(),true,status)-1);
    int last=min(r.layers,lower(r,rect.far2(),false,status));
    radial::Writer<T> w{nullptr,0,0,status};
    for(int k=first;k<last && !w.disjoint;k++)
        w.angular(rect,r.radius[k],r.radius[k+1],T(0.),T(0.),false,true);
    mask[i]=w.disjoint;
}

template<class T>
__global__ void plan(Tree tree,Table table,Rings<T> r,int* first,int* count,int* status) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=tree.count,p=table.count;
    if(i>=n+p)return;
    auto b=i<n?bounds(tree,i):table.patches[i-n].box(tree);
    radial::Rect<T> rect(b,r);
    int k=lower(r,rect.near2(),true,status),last=lower(r,rect.far2(),false,status);
    if(i<n) {
        first[n+p+i]=k;
        count[n+p+i]=max(0,last-k);
        for(int j=0;j<4;j++) {
            double x=value(j&1?rect.x1:rect.x0),y=value(j&2?rect.y1:rect.y0);
            lower(r,x*x+y*y,false,status);
        }
    }
    first[i]=max(k-1,0);
    count[i]=max(0,min(last,r.layers)-first[i]);
}

struct Ranges {
    const int *first,*start;
    __device__ int index(int object,int layer) const {
        int k=layer-first[object];
        return k>=0 && k<start[object+1]-start[object]?start[object]+k:-1;
    }
};

template<bool emit,class T>
__global__ void arrange(Tree tree,Table table,Rings<T> r,Ranges rows,Facet<T>* faces,
                        int* sizes,const int* offsets,radial::Tile<T>* output,int* status) {
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    int n=tree.count,p=table.count;
    if(i>=p+n)return;
    int object=n+i;
    if(rows.start[object]==rows.start[object+1])return;
    bool cylinder=i>=p;
    auto box=cylinder?bounds(tree,i-p):table.patches[i].box(tree);
    radial::Rect<T> rect(box,r);
    T z0=box.lo[r.axis],z1=box.hi[r.axis];
    for(int idx=rows.start[object];idx<rows.start[object+1];idx++) {
        int k=rows.first[object]+idx-rows.start[object];
        int j=idx-rows.start[n];
        auto& f=faces[j];
        radial::Writer<T> w{emit?output+offsets[j]:nullptr,j,emit?offsets[j+1]-offsets[j]:0,status};
        if(cylinder) {
            f.left=rows.index(i-p,k-1);f.right=rows.index(i-p,k);
            f.boundary=k==0?Boundary::Lower:k==r.layers?Boundary::Upper:Boundary::Interior;
            w.angular(rect,T(0.),r.radius[k],z0,z1,true);
        } else {
            auto patch=table.patches[i];
            int d=patch.axis();
            f.left=rows.index(patch.owner,k);
            f.right=patch.neighbor==mesh3d::missing?-1:rows.index(patch.neighbor,k);
            f.normal[d]=T(patch.normalSign());
            f.shift[d]=patch.shift(tree.grid);
            f.boundary=patch.neighbor==mesh3d::missing?Boundary::Box:Boundary::Interior;
            if(f.boundary==Boundary::Box && int(patch.direction)==r.outlet)f.boundary=Boundary::Outflow;
            if(d==r.axis)w.angular(rect,r.radius[k],r.radius[k+1],z0,z1,false);
            else w.side(d==r.v(),rect,r.radius[k],r.radius[k+1],z0,z1);
        }
        if((f.left>=0)+(f.right>=0)!=(f.boundary==Boundary::Interior?2:1) || !w.count)
            atomicOr(status,16);
        if constexpr(emit) {
            if(w.count!=w.capacity)atomicOr(status,32);
        } else sizes[j]=w.count;
    }
}

template<class T>
__global__ void quadrature(const radial::Tile<T>* tiles,Rings<T> r,const Facet<T>* faces,
                           SurfacePoint<T>* q,int* error) {
    auto& tile=tiles[blockIdx.x];
    int i=threadIdx.x;
    auto p=radial::sample(tile,r,faces[tile.face].normal,i);
    if(!(value(p.weight)>0.) || !isfinite(value(p.weight)) || !isfinite(tangent(p.weight)))
        atomicOr(error,64);
    q[blockIdx.x*TriangleRule::count+i]=p;
}

template<class T>
__global__ void measure(Facet<T>* faces,const int* offsets,const SurfacePoint<T>* all) {
    int j=blockIdx.x,k=threadIdx.x;
    auto& f=faces[j];
    auto q=all+offsets[j]*TriangleRule::count;
    int count=offsets[j+1]-offsets[j];
    SurfacePoint<T> m{};
    for(int t=0;t<count;t++) {
        auto a=q[t*TriangleRule::count+k];
        m.weight=m.weight+a.weight;
        m.x=m.x+a.x*a.weight;
        m.normal=m.normal+a.normal*a.weight;
    }
    extern __shared__ double buf[];
    auto data=reinterpret_cast<SurfacePoint<T>*>(buf);
    data[k]=m;
    for(int s=TriangleRule::count/2;s;s/=2) {
        __syncthreads();
        if(k<s) {
            auto a=data[k+s];
            m.weight=m.weight+a.weight;
            m.x=m.x+a.x;
            m.normal=m.normal+a.normal;
            data[k]=m;
        }
    }
    if(!k) {
        f.samples=q;f.tiles=count;
        f.area=m.weight;
        f.centre=m.x*(1./m.weight);
        f.normal=m.normal*(1./m.weight); // average only; samples carry exact normals
    }
}

template<class T>
__global__ void assign(Tree tree,Table table,Rings<T> r,Ranges rows,const Facet<T>* faces,
                       Piece<T>* pieces,int* status) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=tree.count,p=table.count;
    if(i>=n || rows.start[i]==rows.start[i+1])return;
    auto box=bounds(tree,i);
    radial::Rect<T> rect(box,r);
    for(int j=rows.start[i];j<rows.start[i+1];j++) {
        auto& a=pieces[j];
        int k=rows.first[i]+j-rows.start[i];
        a.leaf=i;a.layer=k;
        a.height=box.hi[r.axis]-box.lo[r.axis];
        a.fullLeaf=rect.near2()>=value(r.radius[k]*r.radius[k]) &&
                   rect.far2()<=value(r.radius[k+1]*r.radius[k+1]);
        radial::Writer<T> w{nullptr,0,0,status};
        w.angular(rect,r.radius[k],r.radius[k+1],T(0.),T(0.),false,true);
        if(w.disjoint)atomicOr(status,8);
        Vec<T> first{};
        T area=0.;
        for(int d=0;d<6;d++) {
            auto fan=table.face(i,d);
            for(unsigned l=0;l<fan.count;l++) {
                int id=fan.first+l;
                int idx=rows.index(n+id,k);
                if(idx<0)continue;
                int ref=idx-rows.start[n];
                auto& f=faces[ref];
                bool right=table.patches[id].direction!=d;
                if((right?f.right:f.left)!=j || a.count>=24) {atomicOr(status,128);continue;}
                a.face[a.count++]=right ? -ref-1:ref+1;
                if(d==2*r.axis+1) {
                    first=first+f.centre*f.area;
                    area=area+f.area;
                }
            }
        }
        for(int d=0;d<2;d++) {
            int idx=rows.index(n+p+i,k+d);
            if(idx>=0)a.face[a.count++]=(idx-rows.start[n]+1)*(d?1:-1);
        }
        if(!(value(area)>0.) || a.count<4) {atomicOr(status,256);continue;}
        a.centre=first*(1./area);
        a.centre[r.axis]=T(.5*(box.lo[r.axis]+box.hi[r.axis]));
        a.volume=area*a.height;
    }
}

void scan(int* count,int* offsets,int n,gpu::DeviceArray<std::byte>& work) {
    size_t bytes=0;
    gpu::check(cudaMemsetAsync(count+n,0,sizeof(int)),"ring count end");
    gpu::check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,count,offsets,n+1),"size ring scan");
    work.resizeDiscard(bytes);
    gpu::check(cub::DeviceScan::ExclusiveSum(work.data(),bytes,count,offsets,n+1),"ring scan");
}
int read(const int* ptr) {
    int v=0;
    gpu::check(cudaMemcpy(&v,ptr,sizeof(int),cudaMemcpyDeviceToHost),"ring table length");
    return v;
}
void check(const int* status) {
    int f=read(status);
    if(f&8)throw std::runtime_error("disconnected annulus fragment, refine locally");
    if(f)throw std::runtime_error("invalid annulus, flags="+std::to_string(f));
}
}

template<class T>
const std::uint8_t* RingMesh<T>::markDisconnected(Tree tree,Rings<T> rings) {
    if(!tree.count || tree.count>=INT_MAX || !rings.radius || rings.layers<2 ||
       rings.axis<0 || rings.axis>2 || rings.outlet< -1 || rings.outlet>=6 ||
       (rings.outlet>=0 && rings.outlet/2==rings.axis))
        throw std::invalid_argument("invalid ring preflight");
    status_.resizeDiscard(2);status_.fillBytes(0);
    validate<<<blocks(rings.layers+1),threads>>>(tree.grid,rings,status_.data());
    check(status_.data());
    split_.resizeDiscard(tree.count);
    mark<<<blocks(tree.count),threads>>>(tree,rings,split_.data(),status_.data());
    gpu::check(cudaGetLastError(),"find disconnected sections");
    return split_.data();
}
template<class T>
Mesh<T> RingMesh<T>::build(Tree tree,Table table,Rings<T> rings) {
    if(!tree.count || table.leaves!=tree.count || !table.patches || !table.first ||
       rings.outlet< -1 || rings.outlet>=6 || (rings.outlet>=0 && rings.outlet/2==rings.axis) ||
       !rings.radius || rings.layers<2 || rings.axis<0 || rings.axis>2 ||
       (2LL*tree.count+table.count)*(rings.layers+1LL)>INT_MAX-256)
        throw std::invalid_argument("invalid annular mesh input");
    status_.resizeDiscard(2);status_.fillBytes(0);
    validate<<<blocks(rings.layers+1),threads>>>(tree.grid,rings,status_.data());
    check(status_.data());
    int n=tree.count,p=table.count,total=2*n+p;
    first_.resizeDiscard(total);count_.resizeDiscard(total+1);start_.resizeDiscard(total+1);
    plan<<<blocks(n+p),threads>>>(tree,table,rings,first_.data(),count_.data(),status_.data());
    scan(count_.data(),start_.data(),total,temp_);
    int cells=read(start_.data()+n),faces=read(start_.data()+total)-cells;
    if(!cells || !faces || faces>INT_MAX/3200)throw std::runtime_error("empty or excessive annular mesh");
    cells_.resizeDiscard(cells);cells_.fillBytes(0);
    faces_.resizeDiscard(faces);faces_.fillBytes(0);
    tiles_.resizeDiscard(faces+1);offsets_.resizeDiscard(faces+1);
    Ranges ranges{first_.data(),start_.data()};
    arrange<false,T><<<blocks(p+n),threads>>>(tree,table,rings,ranges,faces_.data(),
        tiles_.data(),nullptr,nullptr,status_.data());
    check(status_.data());
    scan(tiles_.data(),offsets_.data(),faces,temp_);
    int tiles=read(offsets_.data()+faces);
    if(tiles<=0 || tiles>INT_MAX/TriangleRule::count)throw std::overflow_error("annular quadrature size");
    gpu::DeviceArray<radial::Tile<T>> descriptors(tiles);
    arrange<true><<<blocks(p+n),threads>>>(tree,table,rings,ranges,faces_.data(),
        tiles_.data(),offsets_.data(),descriptors.data(),status_.data());
    check(status_.data());
    int points=tiles*TriangleRule::count;
    points_.resizeDiscard(points);
    quadrature<<<tiles,TriangleRule::count>>>(descriptors.data(),rings,faces_.data(),points_.data(),status_.data());
    measure<<<faces,TriangleRule::count,TriangleRule::count*sizeof(SurfacePoint<T>)>>>(
        faces_.data(),offsets_.data(),points_.data());
    assign<<<blocks(n),threads>>>(tree,table,rings,ranges,faces_.data(),cells_.data(),status_.data());
    gpu::check(cudaGetLastError(),"assemble ring mesh");
    check(status_.data());
    return {cells_.data(),faces_.data(),cells,faces,read(status_.data()+1)!=0,
            start_.data(),rings.axis,rings.centre,rings.outlet>=0,rings.deviceCentre};
}
template class RingMesh<double>;
template class RingMesh<Dual>;
} // namespace arborflow::three::sharp
