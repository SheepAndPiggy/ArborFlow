#include "three/forest.cuh"
#include "three/projection.cuh"
#include "check.hpp"
#include <iomanip>
#include <algorithm>
#include <vector>
using namespace arborflow;
using namespace arborflow::three;
namespace {
// A vertex basis (1+-xi)(1+-eta)(1+-zeta)/8 expressed in pressure modes.
__host__ __device__ constexpr double vertexBasis(int corner,int mode) {
    double x=0.125;
    for(int d=0;d<3;d++) if(mode&(1<<d)) x*=(corner&(1<<d)) ? 1/rt3 : -1/rt3;
    return x;
}
// Parent trilinear vertex shape at local corner v in child q. Each
// coordinate is exactly 0, 1/2 or 1.
__host__ __device__ constexpr double parentBasis(int i,int q,int v) {
    int b=q^v;
    if((v^i)&~b) return 0;
    return 1./(1<<((b&1)+((b>>1)&1)+(b>>2)));
}

// Compare every corner, octant and transpose with the explicit basis.
// Each block generates an independent right hand side.
__global__ void transferError(double* err,bool dyadic=false) {
    __shared__ Patch nodes[9];
    __shared__ BpxVector local[8];
    int k=threadIdx.x,i=k%8,q=k/8;
    if(k<8) nodes[8].child[i]=i;
    nodes[q].vertex[i]=-1;
    if(i==0) {
        nodes[q].octant=q;
        nodes[q].parent=0;
    }
    double x=sin(double(k+blockIdx.x*64)*.497);
    // The second FP32 pass uses exactly representable dyadic inputs.
    // The first compares sine data rounded to the storage precision.
    if(dyadic) x=nearbyint(4096*x)/4096;
    local[q].v[i]=x;
    __syncthreads();
    unsigned mask=0xffu<<(threadIdx.x%32/8*8);
    Multilevel m{nodes,nullptr,nullptr,local,local,nullptr};
    x=local[q].v[i];
    double load=0,project=0,coarse=0,child=0;
    for(int j=0;j<8;j++) {
        load+=vertexBasis(i,j)*local[q].v[j];
        project+=vertexBasis(j,i)*local[q].v[j];
        child+=parentBasis(j,q,i)*local[0].v[j];
        for(int l=0;l<8;l++) coarse+=parentBasis(i,l,j)*local[l].v[j];
    }
    double e=fabs(hadamard(vertexScale(i)*x,i,mask)-load);
    e=fmax(e,fabs(vertexScale(i)*hadamard(x,i,mask)-project));
    e=fmax(e,fabs(extend(m,q,i,mask)-child));
    e=fmax(e,fabs(restrictChildren(m,8,i,mask)-coarse));
    err[blockIdx.x*64+k]=e;
}
template<class T>
__global__ void setup(Grid g,Vec<T>* u,double* w,double* dw,double delta) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*27) return;
    auto x=g.cells[k/27].node(k%27);
    Point p=x-Point{0.375+delta,0.5,0.5};
    // Use a smooth level set even at the grid node at the sphere center.
    // The radial distance alone has a cusp and spoils a centered FD sweep.
    double t=20*(dot(p,p)-.125*.125)/(2*.125);
    double m=0.5*(1+tanh(t));
    w[k]=0.0001+0.9999*m;
    if(dw) dw[k]=-0.9999*40*m*(1-m)*p.x/.125;
    // Non-solenoidal field and a cell-local jump so that both volume
    // and mortar contributions are needed.
    double z=sin(2*pi*x.x)*cos(2*pi*x.y);
    double jump=sin(13.*k)*0.15;
    if constexpr(std::is_same_v<T,double>)
        u[k]={z*(1+delta),jump-delta*z,sin(2*pi*x.z)+delta*jump};
    else u[k]={{z,z},{jump,-z},{sin(2*pi*x.z),jump}};
}
__global__ void verify(Grid g,const Tangent* u,double* errors) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=g.count) return;
    for(int t=0;t<2;t++) {
        auto r=divergence(g,u,c,t);
        double a=0;
        for(double v:r.v) a+=v*v;
        double h=g.cells[c].h;
        errors[2*c+t]=a/(h*h*h);
    }
}

// Reconstruct each corrected node with the scalar reference gradient.
// Integrate every Q1 moment directly with its nine GLL products.
__global__ void checkUpdate(Grid g,const Tangent* initial,const Tangent* result,
                            const double* w,const double* dw,const Pressure* p,const Pressure* dp,
                            Point* errors) {
    int k=blockIdx.x*blockDim.x+threadIdx.x,c=k/nodes,l=k%nodes;
    if(c>=g.count) return;
    auto a=gradient(g,p,c,l),b=gradient(g,dp,c,l);
    double worst=0;
    for(int j=0;j<3;j++) {
        auto expected=initial[k][j]-Dual(w[k],dw[k])*Dual(a[j],b[j]);
        auto diff=result[k][j]-expected;
        worst=fmax(worst,fabs(diff.v)/(1+fabs(expected.v)));
        worst=fmax(worst,fabs(diff.d)/(1+fabs(expected.d)));
    }
    if(l<9) {
        int axis=l/3,layer=l%3;
        auto moments=plane(initial,c,axis,layer);
        for(int m=0;m<4;m++) {
            Dual value=0;
            for(int t=0;t<9;t++) {
                int i=t%3,j=t/3;
                auto v=initial[c*nodes+node(axis,layer,i,j)][axis];
                value=value+v*(weight(i)*weight(j)*phi(m,i-1,j-1));
            }
            worst=fmax(worst,fabs(value.v-moments.v[m].v)+fabs(value.d-moments.v[m].d));
        }
    }
    double h=g.cells[c].h;
    errors[k]={worst,l ? 0. : p[c].v[0]*h*h*h,l ? 0. : dp[c].v[0]*h*h*h};
}
}
int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    gpu::DeviceArray<double> err(16*64);
    transferError<<<16,64>>>(err.data());
    auto diff=err.download();
    auto maxError=*std::max_element(diff.begin(),diff.end());
    std::cout<<"BPX transfer max="<<maxError<<'\n';
    if constexpr(std::is_same_v<BpxReal,float>) {
        require(maxError<2.e-6,"rounded FP32 tensor BPX transfer");
        transferError<<<16,64>>>(err.data(),true);
        diff=err.download();
        maxError=*std::max_element(diff.begin(),diff.end());
        std::cout<<"dyadic transfer max="<<maxError<<'\n';
    }
    require(maxError<2e-14,"tensor BPX transfer");
    Forest forest({6,3,1});
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    gpu::DeviceArray<Frame> frame(1);
    setFrame({},step.data(),1,frame.data());
    forest.update(frame.data());
    Topology mesh;
    mesh.assign(forest.mesh());
    auto g=mesh.view();
    int n=g.count, size=27*n;
    gpu::DeviceArray<double> w(size),dw(size),errors(2*n);
    gpu::DeviceArray<Tangent> u(size);
    gpu::DeviceArray<Point> v(size);
    setup<<<blocks(size),threads>>>(g,u.data(),w.data(),dw.data(),0);
    Projection solver({1e-12,1200});
    solver.prepare(g,w.data(),dw.data());
    solver.project(u.data());
    verify<<<blocks(n),threads>>>(g,u.data(),errors.data());
    auto output=u.download();
    auto residual=errors.download();
    double primal=0,deriv=0;
    for(int c=0;c<n;c++) {
        primal+=residual[2*c];
        deriv+=residual[2*c+1];
    }
    auto status=[&](const Projection& engine) {
        SolveStats s;
        gpu::check(cudaMemcpy(&s,engine.stats(),sizeof(s),cudaMemcpyDeviceToHost),"PCG report");
        return s;
    };
    SolveStats report=status(solver);
    std::cout<<"cells="<<n<<" iterations="<<report.maximum<<" failures="<<report.failures
             <<" weak="<<sqrt(primal)<<" tangent="<<sqrt(deriv)<<'\n';
    require(!report.failures && report.calls==2,"two successful projection solves");
    require(sqrt(primal)<1e-7 && sqrt(deriv)<1e-7,"pressure residual");
    gpu::DeviceArray<Tangent> initial(size);
    setup<<<blocks(size),threads>>>(g,initial.data(),w.data(),dw.data(),0);
    checkUpdate<<<blocks(size),threads>>>(g,initial.data(),u.data(),w.data(),dw.data(),
                                         solver.impulse(),solver.derivative(),v.data());
    long double mean=0,dmean=0;
    double worst=0;
    for(auto a:v.download()) {
        require(a.x<1.e-11,"projection correction or normal moment");
        worst=std::max(worst,a.x);
        mean+=a.y;
        dmean+=a.z;
    }
    std::cout<<"correction_max="<<worst<<" gauge="<<mean<<" gauge_tangent="<<dmean<<'\n';
    require(std::abs(mean)<1e-12 && std::abs(dmean)<1e-12,"pressure impulse or tangent mean");
    Projection reference({1e-12,1200,0});
    setup<<<blocks(size),threads>>>(g,u.data(),w.data(),dw.data(),0);
    reference.prepare(g,w.data(),dw.data());
    reference.project(u.data());
    auto baseline=u.download();
    double parity=0;
    for(int k=0;k<size;k++) for(int a=0;a<3;a++) {
        double e=std::abs(baseline[k][a].v-output[k][a].v);
        double t=std::abs(baseline[k][a].d-output[k][a].d);
        require(e<1e-8 && t<1e-8,"preconditioner changed solution");
        parity=std::max({parity,e,t});
    }
    require(status(reference).failures==0 && report.maximum<status(reference).maximum,
            "multilevel should reduce iterations on the reference sphere");
    std::cout<<"block_only="<<status(reference).maximum<<" parity_max="<<parity<<'\n';
    auto perturbed=[&](double delta) {
        setup<<<blocks(size),threads>>>(g,v.data(),w.data(),nullptr,delta);
        solver.prepare(g,w.data(),nullptr,false);
        solver.project(v.data());
        return v.download();
    };
    for(double h:{1e-4,1e-5}) {
        auto minus=perturbed(-h),plus=perturbed(h);
        long double numerator=0,denominator=0;
        for(int k=0;k<size;k++) for(int i=0;i<3;i++) {
            double b=output[k][i].d;
            double a=(plus[k][i]-minus[k][i])/(2*h);
            numerator+=(a-b)*(a-b);
            denominator+=b*b;
        }
        std::cout<<"h="<<h<<" tangent_rel="<<sqrt(numerator/denominator)<<'\n';
        if(h<1e-4) require(sqrt(numerator/denominator)<1e-6,"implicit differentiation");
    }
    require(!status(solver).failures,"perturbed pressure solve");
    // A constant sequence should use its first solution for later solves,
    // including after wraparound of the four-entry history ring.
    Projection repeated({1e-11,1200});
    auto repeat=[&](Stage stage) {
        setup<<<blocks(size),threads>>>(g,v.data(),w.data(),nullptr,0.);
        repeated.project(v.data(),stage);
    };
    setup<<<blocks(size),threads>>>(g,v.data(),w.data(),nullptr,0.);
    repeated.prepare(g,w.data());
    repeat(Stage::Predictor);
    int cold=status(repeated).iterations;
    repeat(Stage::Corrector);
    for(int k=0;k<6;k++) { repeat(Stage::Predictor); repeat(Stage::Corrector); }
    auto history=status(repeated);
    std::cout<<"initial="<<cold<<" repeated="<<history.iterations-cold<<'\n';
    require(cold>10 && history.iterations-cold<cold && history.failures==0,"pressure history");
    repeated.prepare(g,w.data()); // a layout reset must discard even a same-size history
    repeat(Stage::Predictor);
    require(status(repeated).iterations-history.iterations==cold,"obsolete pressure history");
    Projection limited({1e-12,1});
    setup<<<blocks(size),threads>>>(g,v.data(),w.data(),nullptr,1e-5);
    limited.prepare(g,w.data());
    limited.project(v.data());
    require(status(limited).failures==1,"CG iteration failure signal");
}
