#include "loads.cuh"

namespace arborflow::three::sharp {
namespace {
template<class T>
__global__ void gauge(Coupling<T> op,const T* pressure,T target,T* shift) {
    int i=threadIdx.x;
    auto& s=op.space;
    extern __shared__ double buf[];
    auto m=reinterpret_cast<T*>(buf),volume=m+blockDim.x;
    T integral=0.,measure=0.;
    for(int c=i;c<s.domain.count;c+=blockDim.x) {
        auto& a=s.mass[c];
        auto pivot=a.chart.local(s.domain.groups[c].centre),q=curvature(op,c,pressure);
        for(int j=0;j<np;j++) {
            int k=(j&1)+5*((j>>1)&1)+25*(j>>2);
            integral=integral+pressure[c*np+j]*a.integral[k];
        }
        for(int d=0;d<3;d++) {
            int k=d==0 ? 1:d==1 ? 5:25;
            integral=integral+q[d]*(a.integral[2*k]-2.*pivot[d]*a.integral[k]);
        }
        measure=measure+a.integral[0];
    }
    m[i]=integral;volume[i]=measure;
    for(int stride=blockDim.x/2;stride;stride/=2) {
        __syncthreads();
        if(i<stride) {
            m[i]=m[i]+m[i+stride];
            volume[i]=volume[i]+volume[i+stride];
        }
    }
    if(!i)*shift=target-m[0]/volume[0];
}

// Three Gauss points on each Duffy axis cover a trilinear pressure
// in a rotated chart and its normal derivative over any planar facet.
template<class T>
__device__ void pressureIntegral(const Coupling<T>& op,const T* pressure,int c,const Facet<T>& f,
                                bool right,Vec<T> n,T& p,T& slope,Vec<T>& force,
                                const AffineStage<T>* map,T& area) {
    auto& s=op.space;
    auto& a=s.mass[c].chart;
    auto d=directions(a,*s.frame);
    auto m=a.local(s.domain.groups[c].centre);
    auto extra=curvature(op,c,pressure);
    auto v=f.vertex(0,right);
    constexpr double x[]={.11270166537925831,.5,.8872983346207417};
    constexpr double w[]={5./18.,4./9.,5./18.};
    auto q=pressure+np*c;
    p=0.;slope=0.;force={};area=map?T(0.):f.area;
    if(f.tiles) {
        Vec<T> shift{f.shift.x,f.shift.y,f.shift.z};
        for(int k=0;k<f.tiles*TriangleRule::count;k++) {
            auto sample=f.samples[k];
            auto x=a.local(right?sample.x-shift:sample.x);
            auto normal=sample.normal*(f.left<0?-1.:1.);
            T value=sample.weight*pressureValue(q,x,extra,m);
            if(map) {
                auto N=map->conormal(normal);
                T scale=root(dot(N,N));
                area=area+sample.weight*scale;
                p=p+value*scale;
                // H n multiplies the *reference* gradient and pressure.
                // The surface Jacobian cancels in the slope integral.
                normal=map->inverse.world(N);
            } else p=p+value;
            force=force+normal*value;
            slope=slope+sample.weight*dot(pressureGradient(q,x,d,extra,m),normal);
        }
        return;
    }
    for(int k=2;k<f.polygon.count;k++) {
        auto b=f.vertex(k-1,right)-v,e=f.vertex(k,right)-v;
        T det=dot(f.normal,cross(b,e));
        for(int i=0;i<3;i++)for(int j=0;j<3;j++) {
            auto point=a.local(v+b*x[i]+e*((1.-x[i])*x[j]));
            T weight=det*((1.-x[i])*w[i]*w[j]);
            p=p+weight*pressureValue(q,point,extra,m);
            slope=slope+weight*dot(pressureGradient(q,point,d,extra,m),n);
        }
    }
    force=n*p;
}

template<class T>
__global__ void traces(const __grid_constant__ Coupling<T> op,const T* pressure,const T* shift,
                       const Exchange<T>* exchange,FaceLoad<T>* loads,const AffineStage<T>* map) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto& m=op.space.domain;
    if(i>=m.mesh.faceCount)return;
    auto& f=m.mesh.faces[i];
    bool flip=f.left<0;
    int c=m.group[flip ? f.right:f.left];
    int r=m.other(c,flip ? -i-1:i+1);
    if(r==-2) {loads[i]={};return;}
    auto n=op.space.frame->project(f.normal)*(flip ? -1.:1.);
    T p,g,area;
    Vec<T> force;
    pressureIntegral(op,pressure,c,f,flip,n,p,g,force,map,area);
    if(r>=0) {
        T other,slope,peerArea;
        Vec<T> peer;
        pressureIntegral(op,pressure,r,f,true,n,other,slope,peer,map,peerArea);
        p=.5*(p+other);g=.5*(g+slope);
        force=(force+peer)*.5;
    }
    auto flux=exchange[i].momentum;
    Vec<T> shear{};
    if(f.boundary==Boundary::Lower || f.boundary==Boundary::Upper)
        shear=exchange[i].shear*(1./area);
    T datum=(*shift)*area;
    // The open boundary prescribes zero total traction. Its one-sided
    // pressure is useful as an observation but not another force.
    if(map)flux=map->pose.F.world(flux+force+map->weighted(n)*((*shift)*f.area));
    else if(f.boundary!=Boundary::Outflow)flux=flux+force+n*datum;
    loads[i]={flux,shear,(p+datum)/area,g/area,area};
}

template<class T>
__global__ void account(Space<T> s,const Vec<T>* acceleration,const Vec<T>* body,
                        const FaceLoad<T>* face,Balance<T>* result,const AffineStage<T>* map) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    auto& m=s.domain;
    if(c>=m.count)return;
    auto& group=m.groups[c];
    auto& a=s.mass[c];
    Balance<T> b{};
    for(int k=a.first();k<nodes;k++) {
        auto rate=acceleration[c*nodes+k];
        if(a.lift.frame) {
            for(int j=a.first();j<=k;j++) {
                Vec<T> v{};
                for(int h=0;h<3;h++)v[h]=a.inverse(k,j,h)*rate[h];
                b.rate=b.rate+a.integralAction(j,v);
            }
        } else {
            auto weight=a.meanTest(k);
            for(int d=0;d<3;d++)b.rate[d]=b.rate[d]+rate[d]*weight[d];
        }
    }
    for(int j=0;j<group.count;j++) {
        auto& cell=m.mesh.cells[m.member[group.first+j]];
        for(int k=0;k<cell.count;k++) {
            int id=cell.face[k],i=abs(id)-1;
            auto& f=m.mesh.faces[i];
            b.body=b.body+body[2*i+(id<0)];
            auto flux=face[i].flux*(id>0 || f.left<0 ? 1.:-1.);
            if(f.boundary==Boundary::Lower || f.boundary==Boundary::Upper)b.wall=b.wall+flux;
            else b.openFlux=b.openFlux+flux;
        }
    }
    if(map) {
        b.body=map->pose.F.world(b.body);
        b.rate=map->pose.F.world(b.rate);
    }
    result[c]=b;
}
}

template<class T>
void Loads<T>::assemble(Coupling<T> op,const T* p,const Vec<T>* acceleration,
                        const Exchange<T>* x,T meanPressure,const AffineStage<T>* map) {
    int n=op.space.domain.count,f=op.space.domain.mesh.faceCount;
    shift_.resizeDiscard(1);faces_.resizeDiscard(f);cells_.resizeDiscard(n);
    if(op.space.domain.mesh.open) {
        if(Dual(meanPressure).v!=0. || Dual(meanPressure).d!=0.)
            throw std::invalid_argument("outlet already fixes pressure");
        shift_.fillBytes(0);
    } else gauge<<<1,256,512*sizeof(T)>>>(op,p,meanPressure,shift_.data());
    traces<<<blocks(f),threads>>>(op,p,shift_.data(),x,faces_.data(),map);
    account<<<blocks(n),threads>>>(op.space,acceleration,force_.data(),faces_.data(),cells_.data(),map);
    gpu::check(cudaGetLastError(),"sharp face and volume momentum budget");
}
template class Loads<double>;
template class Loads<Dual>;
} // namespace arborflow::three::sharp
