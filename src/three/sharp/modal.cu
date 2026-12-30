#include "modal.cuh"
#include "quadrature.cuh"
#include <stdexcept>

namespace arborflow::three::sharp {
namespace {
template<class T>
__global__ void axes(Vec<T> n,Vec<T> t,Axes<T>* frame,int* err) {
    auto u=t-n*dot(t,n);
    T norm=dot(u,u);
    if(!(value(norm)>1.e-20 && isfinite(value(norm)) && isfinite(tangent(norm)))) {
        *err=1;return;
    }
    auto a=u*(1./root(norm));
    *frame={{a,cross(n,a),n}};
}

template<class T>
__global__ void charts(Partition<T> part,Slab<T> slab,const Axes<T>* frame,
                       int bulk,bool cubic,Mass<T>* mass,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=part.count)return;
    auto& g=part.groups[i];
    auto& a=mass[i];
    auto& m=part.mesh;
    a.wall=g.wall;a.cubic=g.wall && cubic;
    int layer=m.cells[g.root].layer;
    bool outer=!g.wall && (m.plate>=0 ? layer==0 || layer==slab.layers-1:layer==bulk);
    Axes<T> dir=*frame;
    if(outer)dir={{{1.,0.,0.},{0.,1.,0.},{0.,0.,1.}}};
    if(g.wall>0)dir.e[2]=-dir.e[2];
    // Keep the polytope rule even at an axis-aligned cut. Otherwise a
    // small rotation would change the quadrature with no topology event.
    a.rectangular=outer && g.count==1 && m.cells[g.root].fullLeaf;
    Vec<T> lo{},hi{};
    for(int j=0;j<g.count;j++) {
        auto& piece=m.cells[part.member[g.first+j]];
        for(int k=0;k<piece.count;k++) {
            int id=piece.face[k];
            auto& f=m.faces[abs(id)-1];
            for(int b=0;b<f.polygon.count;b++) {
                auto p=dir.project(f.vertex(b,id<0)-g.centre);
                for(int d=0;d<3;d++) {
                    if(value(p[d])<value(lo[d]))lo[d]=p[d];
                    if(value(p[d])>value(hi[d]))hi[d]=p[d];
                }
            }
        }
    }
    auto origin=g.centre;
    for(int d=0;d<3;d++) {
        T centre=.5*(lo[d]+hi[d]),radius=.5*(hi[d]-lo[d]);
        if(d==2 && g.wall) {
            // Keep the coordinate exactly zero on the physical plane.
            int plane=m.plate>=0?m.plate:(g.wall<0?0:slab.layers);
            centre=g.wall*(dot(slab.normal,g.centre)-slab.cut[plane]);
            radius=hi[d]-centre;
        }
        if(!(value(radius)>0.)) {atomicOr(error,2);return;}
        origin=origin+dir.e[d]*centre;
        a.chart.grad.e[d]=dir.e[d]*(1./radius);
    }
    a.chart.origin=origin;
}

// For a homogeneous polynomial of degree k about o,
// div((x-o) p)=(k+3) p. This requires only face quadrature, works
// on nonconvex aggregates too, and retains signed (not absolute) heights.
template<class T>
__global__ void integrate(Partition<T> m,Mass<T>* mass) {
    int c=blockIdx.x,i=threadIdx.x;
    auto& group=m.groups[c];
    auto& a=mass[c];
    constexpr int nq=TriangleRule::count;
    extern __shared__ double data[];
    auto powers=reinterpret_cast<T*>(data);
    T moment=0.;
    int x=i%5,y=i/5%5,z=i/25;
    for(int j=0;j<group.count;j++) {
        auto& cell=m.mesh.cells[m.member[group.first+j]];
        for(int k=0;k<cell.count;k++) {
            int id=cell.face[k];
            if(m.other(c,id)==-2)continue;
            auto& f=m.mesh.faces[abs(id)-1];
            auto p=f.vertex(0,id<0);
            T h=dot(f.normal,p-a.chart.origin)*(id>0?1.:-1.);
            for(int s=2;s<f.polygon.count;s++) {
                if(i<nq) {
                    auto b=f.vertex(s-1,id<0),d=f.vertex(s,id<0);
                    TriangleRule q(i);
                    T jac=dot(f.normal,cross(b-p,d-p));
                    auto xi=a.chart.local(q.point(p,b,d));
                    powers[i]=h*jac*q.w;
                    powers[5*nq+i]=1.;
                    powers[10*nq+i]=1.;
                    for(int r=1;r<=4;r++) {
                        powers[r*nq+i]=powers[(r-1)*nq+i]*xi.x;
                        powers[(5+r)*nq+i]=powers[(4+r)*nq+i]*xi.y;
                    }
                    for(int r=1;r<=6;r++)powers[(10+r)*nq+i]=powers[(9+r)*nq+i]*xi.z;
                }
                __syncthreads();
                if(i<moments) {
                    T sum=0.;
                    for(int q=0;q<nq;q++)
                        sum=sum+powers[x*nq+q]*powers[(5+y)*nq+q]*powers[(10+z)*nq+q];
                    moment=moment+sum;
                }
                __syncthreads();
            }
        }
    }
    if(i<moments)a.integral[i]=moment*(1./(3+x+y+z));
}

// Each lane owns one column of L^{-1}. The Cholesky pivot test uses
// the local diagonal scale to reject loss of rank, not to regularize it.
template<class T>
__global__ void factors(Mass<T>* data,int* err) {
    int i=threadIdx.x;
    auto& a=data[blockIdx.x];
    int first=a.first(),n=nodes-first;
    extern __shared__ double storage[];
    auto L=reinterpret_cast<T*>(storage);
    for(int component=0;component<=((a.cubic||a.lift.frame)?2:0);component+=a.lift.frame?1:2) {
        for(int k=0;k<n;k++) {
            if(i>=k && i<n) {
                T sum=a.entry(i+first,k+first,component);
                for(int j=0;j<k;j++)sum=sum-L[i*n+j]*L[k*n+j];
                L[i*n+k]=sum;
            }
            __syncwarp();
            T pivot=L[k*n+k];
            if(!(value(pivot)>1.e-14*value(a.entry(k+first,k+first,component))) ||
               !isfinite(value(pivot)) || !isfinite(tangent(pivot))) {
                if(!i)atomicOr(err,4);
                return;
            }
            T diag=root(pivot);
            __syncwarp();
            if(i>=k && i<n)L[i*n+k]=i==k ? diag : L[i*n+k]/diag;
            __syncwarp();
        }
        if(i<n) {
            auto inverse=a.triangle(component);
            for(int j=i;j<n;j++) {
                T q=double(i==j);
                for(int k=i;k<j;k++)q=q-L[j*n+k]*inverse[k*(k+1)/2+i];
                inverse[j*(j+1)/2+i]=q/L[j*n+j];
            }
        }
        __syncwarp();
    }
}
}

template<class T>
Space<T> ModalSpace<T>::build(Partition<T> part,Slab<T> slab,Vec<T> t,int bulk,bool cubic) {
    if(part.mesh.axis>=0 || part.count<=0 || bulk<0 || bulk>=slab.layers)
        throw std::invalid_argument("invalid modal domain");
    mass_.resizeDiscard(part.count);mass_.fillBytes(0);
    frame_.resizeDiscard(1);errors_.resizeDiscard(1);errors_.fillBytes(0);
    axes<<<1,1>>>(slab.normal,t,frame_.data(),errors_.data());
    if(errors_.download()[0])throw std::invalid_argument("invalid streamwise axis");
    charts<<<blocks(part.count),threads>>>(part,slab,frame_.data(),bulk,cubic,mass_.data(),errors_.data());
    if(errors_.download()[0])throw std::runtime_error("empty polynomial support");
    integrate<<<part.count,192,17*TriangleRule::count*sizeof(T)>>>(part,mass_.data());
    return finish(part);
}
template<class T>
Space<T> ModalSpace<T>::finish(Partition<T> part) {
    factors<<<part.count,32,nodes*nodes*sizeof(T)>>>(mass_.data(),errors_.data());
    gpu::check(cudaGetLastError(),"sharp physical mass");
    if(errors_.download()[0])throw std::runtime_error("ill-conditioned aggregate mass");
    return {part,frame_.data(),mass_.data()};
}
template class ModalSpace<double>;
template class ModalSpace<Dual>;
} // namespace arborflow::three::sharp
