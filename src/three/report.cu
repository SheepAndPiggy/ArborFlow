#include "report.cuh"
#include "mixed.cuh"
#include "mortar.cuh"

namespace arborflow::three {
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
    a.upwind+=b.upwind;
    a.jump+=b.jump;
    a.gradDiv+=b.gradDiv;
    a.normal+=b.normal;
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
    a.wholeFluidVolume+=b.wholeFluidVolume;
    a.divergenceL1+=b.divergenceL1;
    a.speedL1+=b.speedL1;
    a.normalJumpL1+=b.normalJumpL1;
    a.normalMeanL1+=b.normalMeanL1;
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

// Exclude cut and solid elements from these diagnostics. A wall-aligned
// fluid cell includes its wall trace, but never the adjacent ghost trace.
template<class T>
__global__ void fluidCells(int count,const Boundary<T>* band,std::uint8_t* whole) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=count) return;
    bool fluid=true;
    for(int j=0;j<nodes;j++) {
        if(value(band[c*nodes+j].distance)<0) { fluid=false; break; }
    }
    whole[c]=fluid;
}

// Visit a physical face exactly once. For a hanging face the fine
// side owns the quadrature and evaluates the opposite coarse trace.
template<class T>
__device__ void faceIntegrals(Grid g,int c,const Vec<T>* v,const Vec<T>* flow,
                           const Stress<T>* stress,double nu,const std::uint8_t* whole,Sums& a,bool smooth) {
    double h=g.cells[c].h;
    for(int f=0;f<6;f++) {
        const auto& side=g.face(c,f);
        if(side.piece==4 || (side.piece<0 && f%2==0)) continue;
        int j=side.neighbor[0];
        if(whole && !whole[j]) continue;
        for(int t=0;t<9;t++) {
            int k=faceNode(c,f,t);
            Point u=value(v[k]),other{};
            double eddy=0;
            if(side.piece<0) {
                int b=faceNode(j,f^1,t);
                other=value(v[b]);
                if(!whole) eddy=value(stress[b].eddy);
            } else for(int l=0;l<9;l++) {
                int b=faceNode(j,f^1,l);
                other=other+value(v[b])*fromLarge(side.piece,t,l);
                if(!whole) eddy+=value(stress[b].eddy)*weight(l%3)*weight(l/3);
            }
            double area=h*h*weight(t%3)*weight(t/3);
            auto du=u-other;
            a.normalJumpL1+=area*fabs(du[f/2]);
            a.normalMeanL1+=area*.5*fabs(u[f/2]+other[f/2]);
            if(whole) continue; // the unmasked energy identity is inapplicable
            double jump=area*dot(du,du),m=value(flow[k][f/2]);
            double normal=normalPenalty(u,other);
            a.upwind+=jump*.5*upwindSpeed(m,normal,smooth);
            a.jump+=jump*6/h*(nu+.5*(value(stress[k].eddy)+eddy));
            a.normal+=area*du[f/2]*du[f/2]*normal;
        }
    }
}

template<class T>
__global__ void accumulate(Grid g,const Vec<T>* u,const Vec<T>* w,const Vec<T>* flux,
                           const Vec<T>* rate,const Stress<T>* stress,const Boundary<T>* band,
                           const std::uint8_t* whole,double dt,double nu,Sums* out,bool smooth) {
    Sums a{};
    a.minH=1;
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<g.count) {
        double h=g.cells[c].h,volume=h*h*h;
        a.minH=a.maxH=h;
        bool fluid=!whole || whole[c];
        if(fluid) {
            a.wholeFluidVolume=volume;
            faceIntegrals(g,c,w,flux,stress,nu,whole,a,smooth);
        }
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
            if(!band) a.gradDiv+=weight*du*value(stress[k].gradDiv);
            a.flux+=weight*dm*dm;
            if(fluid) {
                a.divergenceL1+=weight*fabs(du);
                a.speedL1+=weight*speed;
            }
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
                       int changes,const SolveStats* status,bool unmasked,Report* output) {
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
    r.upwindLoss=a.upwind;
    r.jumpLoss=a.jump;
    r.gradDivLoss=a.gradDiv;
    r.normalLoss=a.normal;
    r.budgetValid=unmasked;
    if(unmasked) r.budgetError=a.power+a.molecular+a.subgrid+a.upwind+a.jump+a.gradDiv+a.normal;
    r.maxEddy=a.maxEddy;
    r.maxSpeed=a.maxSpeed;
    r.courant=a.courant;
    r.diffusive=a.diffusive;
    r.solidSlip=a.solidArea ? sqrt(a.solid/a.solidArea) : 0;
    r.bandSlip=a.band ? sqrt(a.slip/a.band) : 0;
    r.wholeFluidVolume=a.wholeFluidVolume;
    r.divergenceL1=a.divergenceL1;
    r.speedL1=a.speedL1;
    r.normalJumpL1=a.normalJumpL1;
    r.normalMeanL1=a.normalMeanL1;
    r.finite=!a.invalid && isfinite(a.weak+a.flux+a.div+a.power+a.energy+a.derivative+r.budgetError)
             && isfinite(a.divergenceL1+a.speedL1+a.normalJumpL1+a.normalMeanL1);
    *output=r;
}
}

template<class T>
const Report* Monitor<T>::collect(Grid g,const Vec<T>* u,const Vec<T>* w,const Vec<T>* massFlux,
                                 const Vec<T>* rate,const Stress<T>* stress,const Boundary<T>* band,
                                 double dt,double viscosity,const int* step,int changes,const SolveStats* status,
                                 bool smooth) {
    int n=blocks(g.count);
    intermediate_.resizeDiscard(n);
    if(band) {
        whole_.resizeDiscard(g.count);
        fluidCells<<<n,threads>>>(g.count,band,whole_.data());
    }
    accumulate<<<n,threads>>>(g,u,w,massFlux,rate,stress,band,band ? whole_.data() : nullptr,
                               dt,viscosity,intermediate_.data(),smooth);
    finish<<<1,threads>>>(g,intermediate_.data(),n,step,dt,changes,status,!band,result_.data());
    gpu::check(cudaGetLastError(),"3D diagnostics");
    return result_.data();
}
template class Monitor<double>;
template class Monitor<Dual>;
} // namespace arborflow::three
