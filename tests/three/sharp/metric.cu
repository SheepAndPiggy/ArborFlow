#include "ring_fixture.cuh"
#include "check.hpp"
#include <chrono>
#include <iomanip>

using namespace sharp_test;
using arborflow::Dual;
namespace {
// F maps (x,y,z) to (a*x+b*y, y/a, z). It preserves volume.
// Build H=F^-1 F^-T independently of the pressure implementation.
template<class T>
__global__ void metric(Symmetric<T>* h,T a,T b) {
    *h={1./(a*a)+b*b,a*a,1.,-a*b,0.,0.};
}

template<class T>
__global__ void seed(Space<T> s,Vec<T>* u) {
    int c=blockIdx.x,j=threadIdx.x;
    if(j>=nodes)return;
    int k=c*nodes+j;
    T w=j<s.mass[c].first()?T(0.):root(s.domain.groups[c].volume);
    u[k]=Vec<T>{cos(.3*k),sin(.25*k),cos(.58*k)}*w;
}

template<class T>
__global__ void prescribed(Space<T> s,T* p) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<np*s.domain.count)p[i]=sin(.203*i);
}
template<class T>
__global__ void push(int n,Vec<T>* g,T a,T b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    // Apply F^-T, then F^-1, without assembling H.
    auto v=g[i];
    T x=v.x/a,y=a*v.y-b*v.x;
    g[i]={x/a-b*y,y*a,v.z};
}

template<class T>
struct State {
    std::vector<Vec<T>> u;
    std::vector<T> p;
};
template<class T>
State<T> test(bool recovery,T a,T b,bool compare,bool bench=false) {
    int roots=bench?12:6;
    RingSpace<T> grid(roots,2,.5,.5,{.1871,.23,.37,.421},true,2,.35,false,true);
    auto s=grid.s;
    auto n=s.domain.count;
    arborflow::three::sharp::Gradient<T> g;
    auto op=g.build(s,recovery);
    gpu::DeviceArray<Symmetric<T>> h(1);
    Projection<T> cached(op,true,nullptr,h.data());
    gpu::DeviceArray<Vec<T>> u(n*nodes);
    gpu::DeviceArray<T> p(n*np),div(n*np);
    auto solve=[&](auto& solver,bool input=true) {
        if(input)seed<<<n,32>>>(s,u.data());
        solver.project(u.data(),nullptr,1.e-12,1.e-13,4096);
    };
    if(compare) {
        // Reuse the same cache and pointer over several deformations.
        for(double q:{1.,.83,1.45}) {
            metric<<<1,1>>>(h.data(),T(q),T(.13));
            solve(cached);
            divergence(op,u.data(),div.data());
            for(Dual d:div.download())require(std::abs(d.v)<1.e-9,"stale metric");
        }
        metric<<<1,1>>>(h.data(),a,b);
        prescribed<<<blocks(n*np),threads>>>(s,p.data());
        gradient(op,p.data(),u.data());
        push<<<blocks(n*nodes),threads>>>(n*nodes,u.data(),a,b);
        solve(cached,false);
        double error=0.,derivative=0.;
        for(auto v:u.download())for(int j=0;j<3;j++) {
            error+=std::pow(Dual(v[j]).v,2);
            derivative+=std::pow(Dual(v[j]).d,2);
        }
        std::cout<<"metric_gradient="<<sqrt(error)<<" du="<<sqrt(derivative)<<'\n';
        require(error<1.e-18 && derivative<1.e-17,"pullback gradient survived");
    }
    metric<<<1,1>>>(h.data(),a,b);
    seed<<<n,32>>>(s,u.data());
    auto original=u.download();
    solve(cached,false);
    State<T> result{u.download(),copy(cached.impulse(),n*np)};
    divergence(op,u.data(),div.data());
    double residual=0.,dual=0.;
    for(Dual d:div.download()) {
        residual+=d.v*d.v;
        dual+=d.d*d.d;
    }
    double work=0.,energy=0.,unweighted=0.;
    auto physical=[&](Vec<T> u) {
        double x=Dual(u.x).v,y=Dual(u.y).v;
        return Point{Dual(a).v*x+Dual(b).v*y,y/Dual(a).v,Dual(u.z).v};
    };
    for(int i=0;i<n*nodes;i++) {
        auto before=physical(original[i]),after=physical(result.u[i]);
        for(int j=0;j<3;j++) {
            work+=(before[j]-after[j])*after[j];
            energy+=before[j]*before[j];
            double w=Dual(result.u[i][j]).v;
            unweighted+=w*(Dual(original[i][j]).v-w);
        }
    }
    std::cout<<"groups="<<n<<" recovery="<<recovery<<" bytes="<<cached.cacheBytes()
             <<" steps="<<cached.stats().steps<<" div="<<sqrt(residual)<<" ddiv="<<sqrt(dual)
             <<" work="<<work/energy<<" euclidean="<<unweighted/energy<<'\n';
    require(residual<1.e-16 && dual<1.e-16 && std::abs(work)<1.e-10*energy,"weighted projection");
    require(std::abs(unweighted)>1.e-5*energy,"metric was not exercised");
    if(!compare)return result;
    Projection<T> free(op,false,nullptr,h.data());
    solve(free);
    auto v=u.download();
    double err=0.,derr=0.;
    for(int i=0;i<n*nodes;i++)for(int j=0;j<3;j++) {
        Dual x=v[i][j],y=result.u[i][j];
        err+=std::pow(x.v-y.v,2);
        derr+=std::pow(x.d-y.d,2);
    }
    std::cout<<"matrix_free_error="<<sqrt(err/energy)<<" derivative="<<sqrt(derr/energy)<<'\n';
    require(err<1.e-17*energy && derr<1.e-16*energy,"cache changed weighted operator");
    if(bench) {
        using Clock=std::chrono::steady_clock;
        for(int i=0;i<5;i++) {
            auto start=Clock::now();
            solve(cached);
            gpu::check(cudaDeviceSynchronize(),"time cached metric projection");
            auto mid=Clock::now();
            solve(free);
            gpu::check(cudaDeviceSynchronize(),"time matrix free metric projection");
            auto end=Clock::now();
            std::cout<<"cached_ms="<<std::chrono::duration<double,std::milli>(mid-start).count()
                     <<" free_ms="<<std::chrono::duration<double,std::milli>(end-mid).count()<<'\n';
        }
    }
    h.upload({{-1.,1.,1.,0.,0.,0.}});
    bool rejected=false;
    try{solve(cached);}catch(const std::runtime_error&){rejected=true;}
    require(rejected,"nonpositive velocity metric accepted");
    return result;
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(10);
    constexpr double a=1.24,b=.31,da=.17,db=-.18;
    for(bool recovery:{false,true}) {
        auto ad=test<Dual>(recovery,{a,da},{b,db},true);
        for(double h:{1.e-4,1.e-5}) {
            auto x=test(recovery,a-da*h,b-db*h,false);
            auto y=test(recovery,a+da*h,b+db*h,false);
            double e[2]{},s[2]{};
            auto add=[&](int i,Dual z,double l,double r) {
                double fd=(r-l)/(2.*h);
                e[i]+=std::pow(z.d-fd,2);
                s[i]+=fd*fd;
            };
            for(std::size_t i=0;i<x.u.size();i++)for(int j=0;j<3;j++)
                add(0,ad.u[i][j],x.u[i][j],y.u[i][j]);
            for(std::size_t i=0;i<x.p.size();i++)add(1,ad.p[i],x.p[i],y.p[i]);
            std::cout<<"h="<<h<<" u_fd="<<sqrt(e[0]/s[0])<<" p_fd="<<sqrt(e[1]/s[1])<<'\n';
            for(int i=0;i<2;i++)require(e[i]<1.e-12*s[i],"metric tangent");
        }
    }
    if(argc>1)test(true,a,b,true,true);
}
