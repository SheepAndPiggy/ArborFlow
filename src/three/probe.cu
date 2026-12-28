#include "probe.cuh"
#include "sample.cuh"

namespace arborflow::three {
namespace {
__device__ double eval(const Pressure& p,Point local) {
    double value=0;
    for(int m=0;m<8;m++) {
        double a=p.v[m];
        for(int d=0;d<3;d++) if(m&(1<<d)) a*=rt3*(2*local[d]-1);
        value+=a;
    }
    return value;
}

template<class T>
__global__ void sampleProbe(Grid g,int resolution,const Vec<T>* u,const T* support,
                            const Pressure* q,const Pressure* dq,const SolveStats* status,
                            double dt,const Point* xyz,int count,Probe<T>* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    output[i]={};
    if(status->failures) return;
    Point p=xyz[i];
    unsigned units=g.roots<<(g.unitLevel-1);
    unsigned coord[3];
    for(int a=0;a<3;a++) {
        double length=a==2 ? g.span() : 1.;
        if(!(p[a]>=0 && p[a]<=length)) return;
        if(p[a]==length) p[a]=0;
        coord[a]=min(unsigned(p[a]*units),(g.axisRoots(a)<<(g.unitLevel-1))-1);
    }
    int c=octree::findLeaf(g.codes,g.count,morton::encode(coord[0],coord[1],coord[2]));
    if(support && value(support[c])<1e-8) return;
    bool valid=true;
    auto v=interpolate(g,resolution,u,Vec<T>{p.x,p.y,p.z},support,valid);
    if(!valid) return;
    // Select the trace belonging to the positive-side leaf on a DG face.
    auto local=(p-g.cells[c].lo)*(1./g.cells[c].h);
    Dual impulse{eval(q[c],local),dq ? eval(dq[c],local) : 0};
    auto pressure=scalar<T>(impulse/dt);
    if(!isfinite(value(pressure)) || !isfinite(tangent(pressure))) return;
    for(int d=0;d<3;d++) if(!isfinite(value(v[d])) || !isfinite(tangent(v[d]))) return;
    output[i]={v,pressure,T(1)};
}
}
template<class T>
void sampleField(Grid g,int resolution,const Vec<T>* v,const T* support,
                 const Projection& projection,double dt,const Point* xyz,int n,Probe<T>* out) {
    sampleProbe<<<blocks(n),threads>>>(g,resolution,v,support,projection.impulse(),
        projection.derivative(),projection.stats(),dt,xyz,n,out);
    gpu::check(cudaGetLastError(),"fixed fluid probes");
}
template void sampleField(Grid,int,const Point*,const double*,const Projection&,double,
                          const Point*,int,Probe<double>*);
template void sampleField(Grid,int,const Tangent*,const Dual*,const Projection&,double,
                          const Point*,int,Probe<Dual>*);
} // namespace arborflow::three
