#include "three/sharp/projection.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <vector>

using namespace arborflow::three;
using namespace arborflow::three::sharp;
using arborflow::Dual;
namespace {
__global__ void mark(octree::OcTreeDeviceView tree,std::uint8_t* flags) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(unsigned(i)<tree.count) {
        auto b=octree::cellBox(tree.grid,tree.codes[i],tree.levels[i]);
        flags[i]=b.lo[0]<.5 && b.lo[2]<.5;
    }
}

template<class T>
__global__ void initial(Space<T> m,int mode,T* p,Vec<T>* v) {
    int c=blockIdx.x,i=threadIdx.x;
    auto& a=m.mass[c];
    auto n=m.frame->e[2];
    T z=dot(a.chart.origin,n);
    Vec<T> b{};
    for(int j=0;j<3;j++) {
        auto g=a.chart.grad.e[j];
        b[j]=dot(g,n)/dot(g,g);
    }
    if(i<np) {
        T x=i==0 ? z:T(0.);
        for(int j=0;j<3;j++)if(i==(1<<j))x=b[j];
        if(mode==3) {
            // p=(n.x)^2/2. The three pure squares are not supplied.
            x=i ? z*x:.5*z*z;
            auto m0=a.chart.local(m.domain.groups[c].centre);
            for(int j=0;j<3;j++)if(i==(1<<j))x=x+m0[j]*b[j]*b[j];
            for(int j=0;j<3;j++)for(int k=j+1;k<3;k++)
                if(i==((1<<j)|(1<<k)))x=b[j]*b[k];
        }
        if(mode==0)x=i==0?1.:0.;
        if(mode==2)x=sin(.364*(np*c+i));
        p[c*np+i]=x;
    }
    if(i<nodes) {
        Vec<T> u{};
        if(i>=a.first()) {
            if(mode==1 || mode==3) {
                for(int j=a.first();j<=i;j++) {
                    int e=a.power(j,2);
                    T s=a.integral[e];
                    if(mode==3)s=z*s+b.x*a.integral[e+1]+b.y*a.integral[e+5]+b.z*a.integral[e+25];
                    u.z=u.z+a.inverse(i,j,2)*s;
                }
            } else for(int j=0;j<3;j++)u[j]=cos((c*nodes+i)*.323+j*.7);
        }
        v[c*nodes+i]=u;
    }
}
template<class T> double val(T a){return a;}
template<> double val(Dual a){return a.v;}
template<class T> double derivOf(T){return 0.;}
template<> double derivOf(Dual a){return a.d;}

template<class T>
__global__ void squareErrors(Coupling<T> op,const T* pressure,Vec<T>* delta) {
    int c=blockIdx.x;
    auto z=curvature(op,c,pressure);
    auto& a=op.space.mass[c].chart;
    for(int j=0;j<3;j++) {
        auto g=a.grad.e[j];
        T h=dot(g,op.space.frame->e[2])/dot(g,g);
        delta[c][j]=.5*h*h-z[j];
    }
}

template<class T> struct Result {
    std::vector<Vec<T>> velocity;
    std::vector<T> pressure;
    std::vector<int> groups;
};

template<class T>
Result<T> test(int roots,Vec<T> n,const std::vector<T>& cut,bool cubic,bool periodic=false,
               bool bench=false,bool cache=false,bool recovery=false) {
    using P=octree::PeriodicAxes;
    octree::OcTreeData tree({{0,0,0},{1,1,1}},{1./roots,1./roots,1./roots},periodic?P::X|P::Z:P::None);
    auto g=tree.deviceView();
    gpu::DeviceArray<std::uint8_t> flags(g.count);
    mark<<<blocks(g.count),threads>>>(g,flags.data());
    tree.splitLeaves(flags.data());tree.balance();g=tree.deviceView();
    mesh3d::FacePatches3D patches;
    gpu::DeviceArray<T> dist;dist.upload(cut);
    Slab<T> slab{n,dist.data(),int(cut.size()-1)};
    SlabMesh<T> mesh;
    Aggregates<T> agg;
    ModalSpace<T> basis;
    Gradient<T> matrix;
    auto pieces=mesh.build(g,patches.build(g),slab);
    auto groups=agg.build(g,slab,pieces);
    auto space=basis.build(groups,slab,{1.,0.,0.},slab.layers/2,cubic);
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    auto op=matrix.build(space,recovery);
    int N=groups.count;
    Projection<T> solver(op,cache);
    double setup=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    std::cout<<"groups="<<N<<" cubic="<<cubic<<" blocks="<<op.blocks<<" dual="<<std::is_same_v<T,Dual>
             <<" cache="<<cache<<" recovery="<<recovery<<" device_loop="<<solver.deviceLoop()<<'\n';
    Result<T> outputs;
    gpu::DeviceArray<T> q(np*N),div(np*N);
    gpu::DeviceArray<Vec<T>> v(nodes*N),w(nodes*N);
    v.fillBytes(0);
    solver.project(v.data(),nullptr,1.e-9,1.e-13,1);
    require(solver.stats().status==1 && !solver.stats().steps,"zero residual not recognized");
    initial<<<N,32>>>(space,2,q.data(),v.data());
    bool limited=false;
    try {solver.project(v.data(),nullptr,1.e-12,0.,1);}
    catch(const std::runtime_error&) {limited=!solver.stats().status && solver.stats().steps==1;}
    require(limited,"iteration limit ignored");
    for(int mode=0;mode<(recovery?4:3);mode++) {
        initial<<<N,32>>>(space,mode,q.data(),v.data());
        if(mode==3) {
            gpu::DeviceArray<Vec<T>> delta(N);
            squareErrors<<<N,1>>>(op,q.data(),delta.data());
            for(auto e:delta.download())for(int j=0;j<3;j++)
                require(std::abs(val(e[j]))<1.e-10 && std::abs(derivOf(e[j]))<1.e-8,"pressure slope support");
        }
        gradient(op,q.data(),w.data());
        divergence(op,v.data(),div.data());
        auto p=q.download(),b=div.download();
        auto u=v.download(),gp=w.download();
        long double power=0.,norm=0.,du=0.,dn=0.,velocity=0.,rhs=0.,dotTangent=0.,dmag=0.;
        for(int i=0;i<N*np;i++) {
            rhs+=val(b[i])*val(b[i]);
            power+=val(p[i])*val(b[i]);norm+=fabs(val(p[i])*val(b[i]));
            dotTangent+=derivOf(p[i])*val(b[i])+val(p[i])*derivOf(b[i]);
            dmag+=fabs(derivOf(p[i])*val(b[i]))+fabs(val(p[i])*derivOf(b[i]));
        }
        for(int i=0;i<N*nodes;i++)for(int j=0;j<3;j++) {
            auto a=u[i][j],d=gp[i][j];
            power-=val(d)*val(a);norm+=fabs(val(a)*val(d));
            dotTangent-=derivOf(a)*val(d)+val(a)*derivOf(d);
            dmag+=fabs(derivOf(a)*val(d))+fabs(val(a)*derivOf(d));
            du+=std::pow(val(d)-(mode%2?val(a):0.),2);
            dn+=std::pow(derivOf(d)-(mode%2?derivOf(a):0.),2);
            velocity+=val(a)*val(a);
        }
        std::cout<<"mode="<<mode<<" pair="<<double(power/(1.+norm))<<" gradient="<<sqrt(double(du))
                 <<" dgradient="<<sqrt(double(dn));
        require(fabsl(power)<1.e-12*(1+norm) && fabsl(dotTangent)<1.e-12*(1+dmag),"work pairing");
        if(!mode) {
            std::cout<<'\n';
            require(du<1.e-18 && dn<1.e-13,"constant pressure");
            continue;
        }
        if(mode%2)require(du<1.e-17 && dn<1.e-12,"linear or quadratic pressure balance");
        else {
            // A random exact gradient detects nulls beyond the pressure gauge.
            v.swap(w);
        }
        solver.project(v.data(),nullptr,1.e-11,1.e-12,4096);
        auto result=v.download();
        gpu::check(cudaMemcpy(b.data(),solver.impulse(),np*N*sizeof(T),cudaMemcpyDeviceToHost),"test pressure");
        double err=0,dErr=0,maxP=0;
        for(int i=0;i<np*N;i++) {
            double e=val(b[i])-val(p[i]);
            if(i%np==0)e-=val(b[0])-val(p[0]);
            maxP=std::max(maxP,std::abs(e));
        }
        for(auto a:result)for(int j=0;j<3;j++) {
            err+=std::pow(val(a[j]),2);
            dErr+=std::pow(derivOf(a[j]),2);
        }
        std::cout<<" iter="<<solver.stats().steps<<" velocity="<<sqrt(err)<<" dvelocity="<<sqrt(dErr)
                 <<" maxP="<<maxP<<'\n';
        require(maxP<1.e-6 && err<1.e-13 && dErr<1.e-8,"pressure recovery");
        if(mode==2) {
            // Reuse a known pressure and then offer it again for a zero
            // RHS. Only the first guess is useful. This exercises both
            // K^T K paths and the tangent solve on a closed domain.
            gpu::DeviceArray<double> guess;
            std::vector<double> g(N*np);
            for(int i=0;i<N*np;i++)g[i]=val(p[i]);
            guess.upload(g);
            v.upload(gp);
            // A tolerance below the small residual of a cached product
            // forces a correction even for this nearly exact seed.
            double tolerance=cache && N>=128 ? 1.e-14:1.e-12;
            solver.project(v.data(),nullptr,1.e-11,tolerance,4096,guess.data());
            require(solver.stats().predicted,"exact pressure guess discarded");
            if(bench)std::cout<<"seed_initial="<<solver.stats().initial
                              <<" seed_final="<<solver.stats().remaining<<" it="<<solver.stats().steps<<'\n';
            double warm=0.;
            for(auto a:v.download())for(int j=0;j<3;j++)
                warm+=std::pow(val(a[j]),2)+std::pow(derivOf(a[j]),2);
            require(warm<1.e-12,"predicted projection changed the gradient solution");
            v.fillBytes(0);
            solver.project(v.data(),nullptr,1.e-11,1.e-12,4096,guess.data());
            require(!solver.stats().predicted && !solver.stats().steps,"poor guess accepted");
            initial<<<N,32>>>(space,mode,q.data(),v.data());
            auto y=v.download();
            solver.project(v.data(),nullptr,1.e-11,1.e-12,4096);
            result=v.download();divergence(op,v.data(),div.data());
            b=div.download();
            long double ortho=0.,weak=0.;
            for(int i=0;i<N*nodes;i++)for(int j=0;j<3;j++)
                ortho+=val(result[i][j])*(val(y[i][j])-val(result[i][j]));
            for(auto a:b)weak+=val(a)*val(a);
            std::cout<<"random iter="<<solver.stats().steps<<" work="<<double(ortho/velocity)
                     <<" weak="<<sqrt(double(weak/rhs))<<'\n';
            require(fabsl(ortho)<1.e-9*velocity && weak<1.e-16*rhs,"orthogonal projection");
            outputs.velocity=std::move(result);
            outputs.pressure.resize(np*N);
            gpu::check(cudaMemcpy(outputs.pressure.data(),solver.impulse(),np*N*sizeof(T),
                                  cudaMemcpyDeviceToHost),"test projected pressure");
            outputs.groups.resize(pieces.count);
            gpu::check(cudaMemcpy(outputs.groups.data(),groups.group,pieces.count*sizeof(int),
                                  cudaMemcpyDeviceToHost),"test aggregation pattern");
            b.assign(N*np,T(0.));b[0]=1.;
            div.upload(b);
            bool rejected=false;
            try {solver.project(v.data(),div.data(),1.e-11,1.e-12,4096,guess.data());}
            catch(const std::runtime_error&){rejected=solver.stats().status==-2;}
            require(rejected,"incompatible normal flux accepted");
        }
    }
    if(bench) {
        auto bytes=sizeof(Block<T>)+(recovery ? sizeof(Block<T,3>)+sizeof(Weights<T>):0);
        std::cout<<"groups="<<N<<" build_ms="<<setup<<" cache_bytes="<<solver.cacheBytes()<<" K_bytes="<<op.blocks*bytes
                 <<" projection_ms";
        for(int i=0;i<7;i++) {
            initial<<<N,32>>>(space,2,q.data(),v.data());
            gpu::check(cudaDeviceSynchronize(),"initialize pressure benchmark");
            auto a=Clock::now();
            solver.project(v.data(),nullptr,1.e-11,1.e-12,4096);
            gpu::check(cudaDeviceSynchronize(),"complete projection");
            auto ms=std::chrono::duration<double,std::milli>(Clock::now()-a).count();
            std::cout<<" "<<ms;
        }
        std::cout<<'\n';
    }
    return outputs;
}
void geometryDerivative(bool cache,bool recovery=false) {
    auto ad=test<Dual>(2,{{2./7,-3./7},{3./7,2./7},6./7},{{.173,.1},{.26,.1},{.83,.1},{1.19,.1}},
                       true,false,false,cache,recovery);
    auto solve=[recovery](double t) {
        double x=cos(t),y=sin(t),r=.1*t;
        return test<double>(2,{(2*x-3*y)/7,(3*x+2*y)/7,6./7},{.173+r,.26+r,.83+r,1.19+r},
                            true,false,false,false,recovery);
    };
    for(double h:{1.e-5,2.e-6}) {
        auto a=solve(-h),b=solve(h);
        require(a.groups==ad.groups && b.groups==ad.groups,"aggregation change in shape check");
        long double dv=0,nv=0,dp=0,nq=0;
        for(std::size_t i=0;i<ad.velocity.size();i++)for(int j=0;j<3;j++) {
            double v=(b.velocity[i][j]-a.velocity[i][j])/(2*h);
            nv+=v*v;dv+=std::pow(v-ad.velocity[i][j].d,2);
        }
        for(std::size_t i=0;i<ad.pressure.size();i++) {
            double q=(b.pressure[i]-a.pressure[i])/(2*h);
            nq+=q*q;dp+=std::pow(q-ad.pressure[i].d,2);
        }
        std::cout<<"angle_step="<<h<<" dv="<<sqrt(double(dv/nv))<<" dp="<<sqrt(double(dp/nq))<<'\n';
        require(dv<1.e-8*nv && dp<1.e-8*nq,"projection shape derivative");
    }
}

void compare(int n,bool bench,bool recovery=false) {
    std::vector<double> cuts{.09,.3,11./14+1.e-6,1.254};
    auto a=test<double>(n,{2./7,3./7,6./7},cuts,true,false,bench,false,recovery);
    auto b=test<double>(n,{2./7,3./7,6./7},cuts,true,false,bench,true,recovery);
    require(a.groups==b.groups,"different meshes in cache comparison");
    double u=0.,p=0.;
    for(std::size_t i=0;i<a.velocity.size();i++)for(int j=0;j<3;j++)
        u=std::max(u,std::abs(a.velocity[i][j]-b.velocity[i][j]));
    for(std::size_t i=0;i<a.pressure.size();i++)
        p=std::max(p,std::abs(a.pressure[i]-b.pressure[i]));
    std::cout<<"cache_velocity_max="<<u<<" cache_pressure_max="<<p<<'\n';
    require(u<1.e-8 && p<1.e-7,"cache accuracy");
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    test<double>(2,{0,1,0},{.09,.27,.73,.91},false,true);
    test<double>(2,{2./7,3./7,6./7},{.17,.26,.49,.83,.91,1.19},true);
    geometryDerivative(false);
    geometryDerivative(true);
    compare(4,argc>1);
    if(argc>1)compare(8,true);
    test<double>(2,{0,1,0},{.09,.27,.73,.91},true,true,false,true,true);
    geometryDerivative(true,true);
    compare(4,argc>1,true);
    if(argc>1)compare(8,true,true);
    if(argc>2)test<double>(16,{2./7,3./7,6./7},{.09,.3,11./14+1.e-6,1.254},
                           true,false,true,true,true);
}
