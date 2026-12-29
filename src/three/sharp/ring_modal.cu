#include "modal.cuh"
#include "quadrature.cuh"
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
constexpr int nq=TriangleRule::count;

template<class T>
__global__ void charts(Partition<T> part,Rings<T> rings,int bulk,Axes<T>* frame,
                       Mass<T>* mass,T* extra,int* error) {
    int c=blockIdx.x,k=threadIdx.x;
    auto& group=part.groups[c];
    auto& m=part.mesh;
    auto& a=mass[c];
    Axes<T> dir{{{1.,0.,0.},{0.,1.,0.},{0.,0.,1.}}};
    if(!c && !k)*frame=dir;
    auto& cell=m.cells[group.root];
    bool outer=!group.wall && cell.layer==bulk;
    auto origin=group.centre;
    T radius=0.;
    if(!outer) {
        auto radial=origin-rings.centre;
        radial[rings.axis]=0.;
        T norm=dot(radial,radial);
        if(!(value(norm)>1.e-30)) {
            if(!k)atomicOr(error,1);
            return;
        }
        auto n=radial*(1./root(norm)),axis=dir.e[rings.axis];
        dir={{cross(axis,n),axis,group.wall>0?-n:n}};
        if(group.wall) {
            radius=rings.radius[group.wall<0?0:rings.layers];
            auto z=origin[rings.axis];
            origin=rings.centre+n*radius;
            origin[rings.axis]=z;
        }
    }

    // Bound the local range of all participating physical patches. The
    // quadrature extrema set a scale, not a replacement integration box.
    Vec<T> size{};
    for(int i=0;i<group.count;i++) {
        auto& piece=m.cells[part.member[group.first+i]];
        for(int h=0;h<piece.count;h++) {
            int id=piece.face[h];
            auto& face=m.faces[abs(id)-1];
            auto shift=id<0 ? Vec<T>{face.shift.x,face.shift.y,face.shift.z}:Vec<T>{};
            for(int j=0;j<face.tiles;j++) {
                auto p=dir.project(face.samples[nq*j+k].x-shift-origin);
                for(int d=0;d<3;d++)
                    if(fabs(value(p[d]))>value(size[d]))size[d]=value(p[d])<0.?-p[d]:p[d];
            }
        }
    }
    extern __shared__ double buf[];
    auto data=reinterpret_cast<Vec<T>*>(buf);
    data[k]=size;
    for(int n=nq/2;n;n/=2) {
        __syncthreads();
        if(k<n) {
            auto b=data[k+n];
            for(int d=0;d<3;d++)if(value(b[d])>value(size[d]))size[d]=b[d];
            data[k]=size;
        }
    }
    if(!k) {
        a.chart.origin=origin;a.wall=group.wall;
        a.rectangular=outer && group.count==1 && cell.fullLeaf;
        for(int d=0;d<3;d++) {
            if(!(value(size[d])>0. && isfinite(value(size[d])) && isfinite(tangent(size[d])))) {
                atomicOr(error,2);return;
            }
            a.chart.grad.e[d]=dir.e[d]*(1./size[d]);
        }
        if(group.wall) {
            T scale=-double(group.wall)/(2.*radius*size.z);
            a.lift={scale*size.z*size.z,scale*size.x*size.x};
            a.extra=extra+c*extraMoments;
        }
    }
}

// Divergence theorem for affine chart monomials. On an arc the signed
// height includes the quadrature-point normal, not the mean face normal.
template<class T>
__global__ void momentsOnArcs(Partition<T> m,Mass<T>* mass) {
    int c=blockIdx.x,i=threadIdx.x;
    auto& group=m.groups[c];
    auto& a=mass[c];
    bool high=i>=moments;
    int j=high?i-moments:i,width=high?4:5;
    int x=j%width+(high?5:0),y=j/width%5,z=j/(5*width);
    int limit=moments+(a.extra?extraMoments:0);
    T total=0.;
    extern __shared__ double buf[];
    auto power=reinterpret_cast<T*>(buf);
    for(int l=0;l<group.count;l++) {
        auto& cell=m.mesh.cells[m.member[group.first+l]];
        for(int k=0;k<cell.count;k++) {
            int id=cell.face[k];
            if(m.other(c,id)==-2)continue;
            auto& face=m.mesh.faces[abs(id)-1];
            for(int t=0;t<face.tiles;t++) {
                if(i<nq) {
                    auto q=face.samples[t*nq+i];
                    auto p=q.x-a.chart.origin;
                    if(id<0)p=p-Vec<T>{face.shift.x,face.shift.y,face.shift.z};
                    auto xi=a.chart.grad.project(p);
                    power[i]=q.weight*dot(q.normal,p)*(id>0?1.:-1.);
                    power[9*nq+i]=power[14*nq+i]=1.;
                    for(int r=1;r<=8;r++)power[r*nq+i]=power[(r-1)*nq+i]*xi.x;
                    for(int r=1;r<=4;r++)power[(9+r)*nq+i]=power[(8+r)*nq+i]*xi.y;
                    for(int r=1;r<=6;r++)power[(14+r)*nq+i]=power[(13+r)*nq+i]*xi.z;
                }
                __syncthreads();
                if(i<limit) {
                    T v=0.;
                    for(int q=0;q<nq;q++)v=v+power[x*nq+q]*power[(9+y)*nq+q]*power[(14+z)*nq+q];
                    total=total+v;
                }
                __syncthreads();
            }
        }
    }
    if(i<limit) {
        T value=total/(3.+x+y+z);
        if(high)a.extra[j]=value;
        else a.integral[j]=value;
    }
}
}

template<class T>
Space<T> ModalSpace<T>::build(Partition<T> part,Rings<T> rings,int bulk) {
    if(part.mesh.axis!=rings.axis || rings.axis<0 || rings.axis>2 || part.count<=0 ||
       !rings.radius || bulk<0 || bulk>=rings.layers)
        throw std::invalid_argument("invalid annular domain");
    mass_.resizeDiscard(part.count);mass_.fillBytes(0);
    extra_.resizeDiscard(std::size_t(part.count)*extraMoments);
    frame_.resizeDiscard(1);errors_.resizeDiscard(1);errors_.fillBytes(0);
    charts<<<part.count,nq,nq*sizeof(Vec<T>)>>>(part,rings,bulk,frame_.data(),mass_.data(),
                                               extra_.data(),errors_.data());
    if(errors_.download()[0])throw std::runtime_error("undefined local cylinder chart");
    momentsOnArcs<<<part.count,320,21*nq*sizeof(T)>>>(part,mass_.data());
    gpu::check(cudaGetLastError(),"annular moments");
    return finish(part);
}

template Space<double> ModalSpace<double>::build(Partition<double>,Rings<double>,int);
template Space<Dual> ModalSpace<Dual>::build(Partition<Dual>,Rings<Dual>,int);
} // namespace arborflow::three::sharp
