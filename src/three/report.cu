#include "report.cuh"
#include "mixed.cuh"

namespace diffibm::three {
namespace {
// Fixed-order device reductions. No host staging of the flow, pressure,
// geometry or local diagnostics. One block handles many cells.
__device__ void add(Sums& a,const Sums& b) {
    a.volume+=b.volume;
    a.energy+=b.energy;
    a.derivative+=b.derivative;
    for(int i=0;i<6;i++) a.momentum[i]+=b.momentum[i];
    a.weak+=b.weak;
    a.flux+=b.flux;
    a.div+=b.div;
    a.area+=b.area;
    a.molecular+=b.molecular;
    a.subgrid+=b.subgrid;
    a.power+=b.power;
    a.minH=fmin(a.minH,b.minH);
    a.maxH=fmax(a.maxH,b.maxH);
    a.maxEddy=fmax(a.maxEddy,b.maxEddy);
    a.maxSpeed=fmax(a.maxSpeed,b.maxSpeed);
    a.courant=fmax(a.courant,b.courant);
    a.diffusive=fmax(a.diffusive,b.diffusive);
    a.solid+=b.solid;
    a.solidArea+=b.solidArea;
    a.slip+=b.slip;
    a.band+=b.band;
    a.invalid+=b.invalid;
}
__device__ Sums reduce(Sums a) {
    __shared__ Sums scratch[threads];
    int i=threadIdx.x;
    scratch[i]=a;
    __syncthreads();
    for(int off=threads/2;off;off/=2) {
        if(i<off) {
            add(a,scratch[i+off]);
            scratch[i]=a;
        }
        __syncthreads();
    }
    return a;
}

template<class T>
__global__ void accumulate(Grid g,const Vec<T>* u,const Vec<T>* w,const Vec<T>* flux,
                           const Vec<T>* rate,const Stress<T>* stress,const Boundary<T>* band,
                           double dt,double nu,Sums* out) {
    Sums a{};
    a.minH=1;
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<g.count) {
        double h=g.cells[c].h,volume=h*h*h;
        a.minH=a.maxH=h;
        auto b=divergence(g,u,c);
        for(double r:b.v) a.weak+=r*r/volume;
        for(int j=0;j<nodes;j++) {
            int k=c*nodes+j;
            double weight=volume*mass(j);
            T fraction=band ? band[k].mu0 : T(1);
            double mask=value(fraction),vol=weight*mask;
            a.volume+=vol;
            T e=dot(u[k],u[k])*fraction*(0.5*weight);
            a.energy+=value(e);
            a.derivative+=tangent(e);
            for(int i=0;i<3;i++) {
                auto p=u[k][i]*fraction*weight;
                a.momentum[i]+=value(p);
                a.momentum[i+3]+=tangent(p);
            }
            auto v=value(w[k]);
            double ss=value(stress[k].strain2), eddy=value(stress[k].eddy);
            double speed=sqrt(dot(v,v));
            a.maxSpeed=fmax(a.maxSpeed,speed);
            a.courant=fmax(a.courant,dt*(fabs(v.x)+fabs(v.y)+fabs(v.z))/h);
            a.diffusive=fmax(a.diffusive,dt*(eddy+nu)/(h*h));
            a.maxEddy=fmax(a.maxEddy,eddy);
            a.molecular+=2*vol*nu*ss;
            a.subgrid+=2*vol*eddy*ss;
            a.power+=vol*dot(v,value(rate[k]));
            if(!isfinite(speed) || !isfinite(eddy) || !isfinite(ss) || !isfinite(tangent(e)) ||
               !isfinite(value(e)) || eddy<0) ++a.invalid;
            double du=0,dm=0;
            for(int axis=0;axis<3;axis++) {
                int i=coordinate(j,axis);
                for(int l=0;l<3;l++) {
                    int p=k+(l-i)*stride(axis);
                    du+=deriv(i,l)*value(w[p][axis])/h;
                    dm+=deriv(i,l)*value(flux[p][axis])/h;
                }
            }
            a.flux+=weight*dm*dm;
            if(!band || value(band[k].distance)>=0) {
                a.div+=weight*du*du;
                a.area+=weight;
            }
            if(band) {
                auto delta=v-value(band[k].wall);
                double slip=dot(delta,delta);
                if(mask==0 && value(band[k].extension)==0) {
                    a.solid+=weight*slip;
                    a.solidArea+=weight;
                }
                a.slip+=vol*(1-mask)*slip;
                a.band+=vol*(1-mask);
            }
        }
    }
    a=reduce(a);
    if(!threadIdx.x) out[blockIdx.x]=a;
}
__global__ void finish(Grid g,const Sums* partial,int n,const int* step,double dt,
                       int changes,const SolveStats* status,Report* output) {
    Sums a{};
    a.minH=1;
    for(int i=threadIdx.x;i<n;i+=threads) add(a,partial[i]);
    a=reduce(a);
    if(threadIdx.x) return;
    Report r{};
    r.step=*step;
    r.leaves=g.count;
    r.mortars=g.mortarCount;
    r.changes=changes;
    r.pressure=*status;
    r.time=dt*(*step);
    r.volume=a.volume;
    r.minH=a.minH;
    r.maxH=a.maxH;
    r.energy={a.energy,a.derivative};
    for(int j=0;j<3;j++) r.momentum[j]={a.momentum[j],a.momentum[j+3]};
    r.weakDivergence=sqrt(a.weak);
    r.fluxDivergence=sqrt(a.flux);
    r.fluidDivergence=a.area ? sqrt(a.div/a.area) : 0;
    r.molecularLoss=a.molecular;
    r.subgridLoss=a.subgrid;
    r.momentumPower=a.power;
    r.maxEddy=a.maxEddy;
    r.maxSpeed=a.maxSpeed;
    r.courant=a.courant;
    r.diffusive=a.diffusive;
    r.solidSlip=a.solidArea ? sqrt(a.solid/a.solidArea) : 0;
    r.bandSlip=a.band ? sqrt(a.slip/a.band) : 0;
    r.finite=!a.invalid && isfinite(a.weak+a.flux+a.div+a.power+a.energy+a.derivative);
    *output=r;
}
}

template<class T>
const Report* Monitor<T>::collect(Grid g,const Vec<T>* u,const Vec<T>* w,const Vec<T>* massFlux,
                                 const Vec<T>* rate,const Stress<T>* stress,const Boundary<T>* band,
                                 double dt,double viscosity,const int* step,int changes,const SolveStats* status) {
    int n=blocks(g.count);
    intermediate_.resizeDiscard(n);
    accumulate<<<n,threads>>>(g,u,w,massFlux,rate,stress,band,dt,viscosity,intermediate_.data());
    finish<<<1,threads>>>(g,intermediate_.data(),n,step,dt,changes,status,result_.data());
    gpu::check(cudaGetLastError(),"3D diagnostics");
    return result_.data();
}
template class Monitor<double>;
template class Monitor<Dual>;
} // namespace diffibm::three
