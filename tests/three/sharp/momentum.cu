#include "ring_fixture.cuh"
#include "three/sharp/momentum.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>

using namespace sharp_test;
namespace {
constexpr double nu=.017,body=.32;
struct Channel {
    double lo,hi;
    __device__ Point velocity(Point x,double) const {
        double s=(x.z-lo)*(hi-x.z);
        return {s,-.3*s,0.};
    }
    __device__ Point force(Point,double) const {return {2.*nu,-.6*nu,body};}
};
struct Rest {
    __device__ Point velocity(Point,double) const {return {};}
    __device__ Point force(Point,double) const {return {};}
};

// Independent analytic simplex moments, including the omitted
// barycentric coordinate. A malformed rule must not pass an energy
// check simply because both halves of the skew pair used it.
__device__ double factorial(int n) {
    double v=1.;
    for(int i=2;i<=n;i++)v*=i;
    return v;
}
__global__ void cubature(double* errors) {
    int id=threadIdx.x+blockIdx.x*blockDim.x;
    if(id>=13*13*13)return;
    int i=id%13,j=id/13%13,k=id/169;
    double worst=0.;
    for(int l=0;l<=12-i-j-k;l++) {
        double v=0.;
        for(auto q:weak::tetrahedron12) {
            double a=1.-q.x-q.y-q.z;
            if(!(a>0. && q.x>0. && q.y>0. && q.z>0. && q.w>0.))worst=1.;
            v+=q.w*pow(q.x,i)*pow(q.y,j)*pow(q.z,k)*pow(a,l);
        }
        double exact=6.*factorial(i)*factorial(j)*factorial(k)*factorial(l)/factorial(i+j+k+l+3);
        worst=fmax(worst,fabs(v/exact-1.));
    }
    errors[id]=worst;
}

__global__ void perturb(Space<double> m,Point* v) {
    int c=blockIdx.x,i=threadIdx.x;
    if(i>=nodes)return;
    int index=c*nodes+i;
    double a=i<m.mass[c].first()?0.:.04*sqrt(m.domain.groups[c].volume);
    v[index]={a*cos(index*.371),a*sin(.673*index),a*sin(index*1.37)};
}

void budget(Coupling<double> coupling,bool bench) {
    auto s=coupling.space;
    auto& m=s.domain;
    int n=m.count;
    Projection<double> solver(coupling,true);
    Momentum<double> residual(coupling);
    Momentum<double> reference(coupling,false);
    gpu::DeviceArray<Point> v(n*nodes),r(n*nodes);
    perturb<<<n,32>>>(s,v.data());
    solver.project(v.data(),nullptr,1.e-12,1.e-12);
    auto u=v.download();
    auto faces=copy(m.mesh.faces,m.mesh.faceCount);
    auto groups=copy(m.group,m.mesh.count);
    auto cells=copy(m.groups,m.count);
    for(auto param:{Transport<double>{0.,0.},{nu,0.},{nu,.5},{nu,0.,Diffusion::Laplace,Penalty::Trace}}) {
        if(param.penalty==Penalty::Trace && m.mesh.axis<0)continue;
        auto run=[&](auto& op) {
            op.residual(v.data(),r.data(),Rest{},0.,0.,param);
            gpu::check(cudaDeviceSynchronize(),"finish residual");
        };
        run(residual);
        auto y=r.download();
        // No imposed normal flow in this check. The acceleration
        // correction must do no work on the projected velocity.
        solver.project(r.data(),nullptr,1.e-12,1.e-12,4096);
        auto projected=r.download();
        run(reference);
        auto ref=r.download();
        double err=0.,norm=0.;
        for(int i=0;i<n*nodes;i++)for(int j=0;j<3;j++) {
            err+=std::pow(y[i][j]-ref[i][j],2);
            norm+=ref[i][j]*ref[i][j];
        }
        std::cout<<"relative_delta="<<std::sqrt(err/norm)<<" ";
        require(err<2.5e-7*norm,"volume quadrature sensitivity on rough fields");
        auto f=copy(residual.exchanges(),m.mesh.faceCount);
        long double work=0,diss=0.,pressureWork=0.,scale=0.;
        for(auto q:f)diss+=q.upwind;
        for(int i=0;i<n*nodes;i++)for(int j=0;j<3;j++) {
            work+=u[i][j]*y[i][j];
            double w=u[i][j]*(projected[i][j]-y[i][j]);
            pressureWork+=w;scale+=std::abs(w);
        }
        // Check every control volume independently. On strongly constrained
        // cells the constant velocity test is not in the active space.
        std::vector<Point> balance(n);
        std::vector<double> mass(n);
        for(int i=0;i<m.mesh.faceCount;i++)for(int side:{0,1}) {
            int piece=side ? faces[i].right:faces[i].left;
            if(piece<0)continue;
            int c=groups[piece];
            double sign=side && faces[i].left>=0 ? -1.:1.;
            mass[c]+=sign*f[i].mass;
            for(int j=0;j<3;j++)balance[c][j]+=sign*f[i].momentum[j];
        }
        double dm=0.,dp=0.;
        for(int c=0;c<n;c++) {
            dm=std::max(dm,std::abs(mass[c]));
            if(cells[c].wall)continue;
            for(int j=0;j<3;j++)
                dp=std::max(dp,std::abs(balance[c][j]+std::sqrt(cells[c].volume)*y[c*nodes][j]));
        }
        std::cout<<"nu="<<param.viscosity<<" cw="<<param.cw<<" trace="<<(param.penalty==Penalty::Trace)
                 <<" work="<<double(work)
                 <<" upwind="<<double(diss)<<" balance="<<double(work+diss)
                 <<" cell_mass="<<dm<<" free_momentum="<<dp
                 <<" pressure_work="<<double(pressureWork)<<" pressure_scale="<<double(scale)<<'\n';
        require(fabsl(pressureWork)<1.e-10*(1.+scale),"pressure work on a divergence-free state");
        require(dm<1.e-10 && dp<1.e-10,"nonconservative interface");
        require(diss>0.,"missing interface dissipation");
        if(param.viscosity)require(work+diss<0.,"viscous energy growth");
        else require(fabsl(work+diss)<1.e-10*diss,"advective energy balance");
        if(!bench)continue;
        std::cout<<"ms(reference,compact)";
        for(int i=0;i<7;i++) {
            double ms[2]{};
            for(int j=0;j<2;j++) {
                int fast=(i+j)%2;
                auto t=std::chrono::steady_clock::now();
                run(fast?residual:reference);
                ms[fast]=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
            }
            std::cout<<" "<<ms[0]<<","<<ms[1];
        }
        std::cout<<'\n';
    }
}

void steady(int roots,bool cubic,bool periodic,bool bench,bool recovery=false) {
    using P=octree::PeriodicAxes;
    auto normal=periodic ? Point{0.,1.,0.}:Point{2./7,3./7,6./7};
    Channel channel{.173,periodic?.871:1.19};
    Fixture<double> grid(roots,normal,{channel.lo,.26,.41,.63,.82,channel.hi},cubic,periodic?P::X|P::Z:P::None,recovery);
    auto s=grid.space;
    auto& m=s.domain;
    int n=m.count;
    std::cout<<"groups="<<n<<" pieces="<<m.mesh.count<<" faces="<<m.mesh.faceCount
             <<" cubic="<<cubic<<" periodic="<<periodic<<'\n';
    Projection<double> solver(grid.op,true);
    Momentum<double> op(grid.op);
    gpu::DeviceArray<Point> v(n*nodes),r(n*nodes);
    gpu::DeviceArray<double> d(n*np);
    op.initialize(v.data(),channel,0.);
    divergence(grid.op,v.data(),d.data());
    auto b=copy(op.prescribed(),n*np),du=d.download();
    double weakError=0.;
    for(int i=0;i<n*np;i++)weakError+=std::pow(du[i]-b[i],2);
    std::cout<<"weak_L2="<<sqrt(weakError);
    require(weakError<1.e-18,"projected initial divergence");
    op.residual(v.data(),r.data(),channel,0.,0.,{nu,.5});
    auto f=copy(op.exchanges(),m.mesh.faceCount);
    auto faces=copy(m.mesh.faces,m.mesh.faceCount);
    double shear=0.,area=0.,net=0.;
    for(int i=0;i<m.mesh.faceCount;i++) {
        auto& face=faces[i];
        if(face.boundary==Boundary::Interior)continue;
        net+=f[i].mass;
        if(face.boundary==Boundary::Box)continue;
        double exact=nu*(channel.hi-channel.lo)*face.area;
        for(int j=0;j<3;j++) {
            double a=j==0?1.:j==1?-.3:0.;
            shear=std::max(shear,std::abs(f[i].momentum[j]/exact-a));
        }
        area+=face.area;
    }
    std::cout<<" mass="<<net<<" wall_area="<<area<<" max_shear_error="<<shear;
    require(area>0. && shear<2.e-7 && std::abs(net)<1.e-11,"physical shear or boundary flux");
    // Time-independent normal datum has zero derivative. Projection of
    // the acceleration should remove only the imposed pressure gradient.
    solver.project(r.data(),nullptr,1.e-11,1.e-12);
    auto y=r.download();
    double error=0.;
    for(auto a:y)for(int i=0;i<3;i++)error+=a[i]*a[i];
    auto mass=copy(s.mass,n);
    auto pressure=copy(solver.impulse(),np*n);
    auto height=[&](Point a){return normal.x*a.x+normal.y*a.y+normal.z*a.z;};
    double gauge=pressure[0]-body*height(mass[0].chart.origin),dp=0.;
    for(int i=0;i<n;i++)for(int j=0;j<np;j++) {
        auto& a=mass[i].chart;
        double exact=j==0 ? body*height(a.origin)+gauge:0.;
        for(int d=0;d<3;d++)if(j==(1<<d)) {
            auto v=a.grad.e[d];
            exact=body*height(v)/(v.x*v.x+v.y*v.y+v.z*v.z);
        }
        dp=std::max(dp,std::abs(pressure[i*np+j]-exact));
    }
    std::cout<<" acceleration_L2="<<sqrt(error)<<" max_pressure_error="<<dp<<'\n';
    require(error<1.e-12 && dp<1.e-6,"tilted Poiseuille balance");
    budget(grid.op,bench);
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    gpu::DeviceArray<double> errors(13*13*13);
    cubature<<<blocks(errors.size()),threads>>>(errors.data());
    auto q=errors.download();
    double max=*std::max_element(q.begin(),q.end());
    std::cout<<"degree=12 points="<<weak::tetraPoints<<" moment_error="<<max<<'\n';
    require(max<1.e-12,"positive tetrahedral rule");
    steady(2,false,true,false);
    steady(2,true,false,false);
    steady(2,true,false,false,true);
    for(bool frame:{false,true}) {
        RingSpace<double> ring(8,2,.49,.503,{.1871,.224,.261,.32,.361,.421},true,2,.35,frame);
        arborflow::three::sharp::Gradient<double> gradient;
        std::cout<<"annulus groups="<<ring.s.domain.count<<" frame="<<frame<<'\n';
        budget(gradient.build(ring.s,true),false);
    }
    if(argc>1) {
        steady(4,true,false,true);
        steady(8,true,false,true);
    }
}
