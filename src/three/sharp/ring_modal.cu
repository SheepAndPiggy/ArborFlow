#include "modal.cuh"
#include "quadrature.cuh"
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
constexpr int nq=TriangleRule::count;

template<class T>
__global__ void charts(Partition<T> part,Rings<T> rings,int bulk,Axes<T>* frame,
                       Mass<T>* mass,bool rotating,RingBand band,int* error) {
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
        auto radial=origin-rings.centreAtCut();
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
            origin=rings.centreAtCut()+n*radius;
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
            a.lift={scale*size.z*size.z,scale*size.x*size.x,nullptr};
        }
        // The rotating wall already has a cubic tangential mode. Its
        // neighbours can use the same order with scalar components.
        if(group.wall && rotating)atomicAdd(error+1,1);
        else {
            if(!outer)a.lift.band=band;
            if(group.wall || a.lift.enriched())atomicAdd(error+2,1);
        }
    }
}

// Positive cross-section quadrature, exact axial moments. The radial
// polynomial chi is constant along each generator of the cylinder.
template<class T>
__global__ void __launch_bounds__(960) frameMoments(Partition<T> m,Mass<T>* mass,CylinderFrame<T>* frames,int* slot) {
    int c=blockIdx.x,i=threadIdx.x;
    auto& a=mass[c];
    if(!a.wall)return;
    if(!i) {
        auto& frame=frames[atomicAdd(slot,1)];
        a.lift.frame=&frame;
        for(int d=0;d<3;d++) {
            auto g=a.chart.grad.e[d];
            frame.unit.e[d]=g*(1./root(dot(g,g)));
        }
        frame.turn=(-2.*a.wall)*root(a.lift.a*a.lift.b);
    }
    static_assert(CylinderFrame<T>::count<=960);
    int x=i%7,y=i/7%5,z=i/35%3,p=i/CylinderFrame<T>::stride;
    T sum=0.;
    auto& group=m.groups[c];
    int axis=m.mesh.axis;
    extern __shared__ double buf[];
    auto q=reinterpret_cast<T*>(buf);
    for(int j=0;j<group.count;j++) {
        auto& cell=m.mesh.cells[m.member[group.first+j]];
        for(int k=0;k<cell.count;k++) {
            int id=cell.face[k];
            auto& face=m.mesh.faces[abs(id)-1];
            if(value(face.normal[axis])*(id<0?-1.:1.)<.5)continue;
            for(int t=0;t<face.tiles;t++) {
                if(i<nq) {
                    auto s=face.samples[t*nq+i];
                    if(id<0)s.x[axis]=s.x[axis]-face.shift[axis];
                    auto u=a.chart.local(s.x);
                    T half=.5*cell.height*a.chart.grad.e[1][axis],h2=half*half;
                    T mid=u.y-half,m2=mid*mid,chi=a.lift.factor(u);
                    q[7*nq+i]=1.;q[8*nq+i]=mid;q[9*nq+i]=m2+h2/3.;
                    q[10*nq+i]=mid*(m2+h2);
                    q[11*nq+i]=m2*m2+2.*m2*h2+.2*h2*h2;
                    q[i]=s.weight*cell.height;
                    q[12*nq+i]=1.;q[15*nq+i]=chi;
                    for(int h=1;h<=6;h++) {
                        q[h*nq+i]=q[(h-1)*nq+i]*u.x;
                        if(h<3)q[(12+h)*nq+i]=q[(11+h)*nq+i]*u.z;
                    }
                    for(int h=1;h<=8;h++)q[(15+h)*nq+i]=q[(14+h)*nq+i]*chi;
                }
                __syncthreads();
                if(i<CylinderFrame<T>::count)for(int l=0;l<nq;l++)
                    sum=sum+q[x*nq+l]*q[(7+y)*nq+l]*q[(12+z)*nq+l]*q[(15+p)*nq+l];
                __syncthreads();
            }
        }
    }
    __syncthreads();
    if(i<CylinderFrame<T>::count)a.lift.frame->integral[i]=sum;
}

// Integrate each extruded piece through its upper patches, including
// internal subfaces of a stepped aggregate. Transverse quadrature is
// positive. The local axial coordinate spans [mid-half,mid+half].
template<class T>
__device__ void axialPowers(T* out,T mid,T half,bool sixth) {
    T a=mid*mid,b=half*half;
    out[nq]=mid;
    out[2*nq]=a+b/3.;
    out[3*nq]=mid*(a+b);
    out[4*nq]=a*a+2.*a*b+.2*b*b;
    if(sixth) {
        out[5*nq]=mid*(a*a+(10./3.)*a*b+b*b);
        out[6*nq]=a*a*a+5.*a*a*b+3.*a*b*b+b*b*b/7.;
    }
}

template<class T>
__global__ void momentsOnArcs(Partition<T> m,Mass<T>* mass,bool rotating,T* extra,int* slot) {
    int c=blockIdx.x,i=threadIdx.x;
    auto& group=m.groups[c];
    auto& a=mass[c];
    bool extended=(a.wall && !rotating) || a.lift.enriched();
    if(!i && extended)a.extra=extra+std::size_t(atomicAdd(slot,1))*extraMoments;
    __syncthreads();
    int limit=moments+(extended?extraMoments:0);
    bool high=i>=moments;
    int j=high?i-moments:i;
    int x=i%5,y=i/5%5,z=i/25;
    if(high && i<limit) {
        // Invert the packing of Mass::raw for x+z <= 10.
        int pair=j/5;
        y=j%5;
        if(pair<21) {
            x=5;z=pair;
            while(z>=11-x){z-=11-x;++x;}
        } else {
            x=pair-(pair<25?21:25);
            z=pair<25?7:8;
        }
    }
    T total=0.;
    extern __shared__ double buf[];
    auto power=reinterpret_cast<T*>(buf);
    int axis=m.mesh.axis;
    // In a radial chart y is axial. In a Cartesian chart the extrusion
    // may be any coordinate. Only Cartesian z can require powers 5,6.
    int dir=value(a.chart.grad.e[1][axis])!=0.?1:axis;
    for(int l=0;l<group.count;l++) {
        auto& cell=m.mesh.cells[m.member[group.first+l]];
        T half=.5*cell.height*a.chart.grad.e[dir][axis];
        for(int k=0;k<cell.count;k++) {
            int id=cell.face[k];
            auto& face=m.mesh.faces[abs(id)-1];
            if(value(face.normal[axis])*(id>0?1.:-1.)<.5)continue;
            for(int t=0;t<face.tiles;t++) {
                if(i<nq) {
                    auto q=face.samples[t*nq+i];
                    if(id<0)q.x[axis]=q.x[axis]-face.shift[axis];
                    auto xi=a.chart.local(q.x);
                    power[i]=power[11*nq+i]=power[16*nq+i]=1.;
                    if(dir!=0)for(int r=1;r<=(extended?10:4);r++)
                        power[r*nq+i]=power[(r-1)*nq+i]*xi.x;
                    if(dir!=1)for(int r=1;r<=4;r++)
                        power[(11+r)*nq+i]=power[(10+r)*nq+i]*xi.y;
                    if(dir!=2)for(int r=1;r<=(extended?8:6);r++)
                        power[(16+r)*nq+i]=power[(15+r)*nq+i]*xi.z;
                    int offset=dir==0?0:dir==1?11:16;
                    auto column=power+offset*nq+i;
                    axialPowers(column,xi[dir]-half,half,dir==2);
                    for(int r=0;r<=(dir==2?6:4);r++)column[r*nq]=column[r*nq]*(q.weight*cell.height);
                }
                __syncthreads();
                if(i<limit) {
                    T v=0.;
                    for(int q=0;q<nq;q++)v=v+power[x*nq+q]*power[(11+y)*nq+q]*power[(16+z)*nq+q];
                    total=total+v;
                }
                __syncthreads();
            }
        }
    }
    if(i<limit) {
        if(high)a.extra[j]=total;
        else a.integral[j]=total;
    }
}
}

template<class T>
Space<T> ModalSpace<T>::build(Partition<T> part,Rings<T> rings,int bulk,bool rotating,RingBand band) {
    if(part.mesh.axis!=rings.axis || rings.axis<0 || rings.axis>2 || part.count<=0 ||
       !rings.radius || bulk<0 || bulk>=rings.layers)
        throw std::invalid_argument("invalid annular domain");
    mass_.resizeDiscard(part.count);mass_.fillBytes(0);
    frame_.resizeDiscard(1);errors_.resizeDiscard(3);errors_.fillBytes(0);
    charts<<<part.count,nq,nq*sizeof(Vec<T>)>>>(part,rings,bulk,frame_.data(),mass_.data(),
                                               rotating,band,errors_.data());
    auto status=errors_.download();
    if(status[0])throw std::runtime_error("undefined local cylinder chart");
    extra_.resizeDiscard(std::size_t(status[2])*extraMoments);
    errors_.fillBytes(0);
    momentsOnArcs<<<part.count,320,25*nq*sizeof(T)>>>(part,mass_.data(),rotating,extra_.data(),errors_.data()+2);
    if(rotating) {
        cylinders_.resizeDiscard(status[1]);
        frameMoments<<<part.count,960,24*nq*sizeof(T)>>>(part,mass_.data(),cylinders_.data(),errors_.data()+1);
    }
    gpu::check(cudaGetLastError(),"annular moments");
    auto space=finish(part);
    space.rotating=rotating;
    return space;
}

template Space<double> ModalSpace<double>::build(Partition<double>,Rings<double>,int,bool,RingBand);
template Space<Dual> ModalSpace<Dual>::build(Partition<Dual>,Rings<Dual>,int,bool,RingBand);
} // namespace arborflow::three::sharp
