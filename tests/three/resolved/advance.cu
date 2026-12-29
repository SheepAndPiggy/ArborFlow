#include "three/resolved/solver.cuh"
#include "check.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <random>
#include <vector>

using namespace arborflow::three;
using namespace arborflow::three::resolved;
using arborflow::Dual;
namespace {
constexpr double viscosity=.005;
// Manufactured solution from two curls. All velocity components,
// tangential transports and the normal pressure derivative are active.
struct Exact {
    Point velocity,forcing;
};
__device__ Exact manufactured(Point p,double time) {
    double sx=sin(p.x),cx=cos(p.x),sz=sin(p.z),cz=cos(p.z),y=p.y;
    double f=y*y*(2-y)*(2-y),d=4*y*(2-y)*(1-y),dd=8-24*y+12*y*y,ddd=24*(y-1);
    double a=.2*cos(3*time),da=-.6*sin(3*time),b=.125*sin(1+2*time);
    Point v{d*sx*cz,-2*f*cx*cz,d*cx*sz};
    Point dx{d*cx*cz,2*f*sx*cz,-d*sx*sz};
    Point dy{dd*sx*cz,-2*d*cx*cz,dd*cx*sz};
    Point dz{-d*sx*sz,2*f*cx*sz,d*cx*cz};
    Point lap=Point{ddd*sx*cz,-2*dd*cx*cz,ddd*cx*sz}-v*2.;
    Point gradP{cx*sz*(y-1),sx*sz,sx*cz*(y-1)};
    auto transport=dx*v.x+dy*v.y+dz*v.z;
    return {v*a,v*da+transport*(a*a)+gradP*b-lap*(a*viscosity)};
}
enum class Mode { Steady, Temporal, Spatial };
template<Mode mode,bool initial>
__global__ void exact(Mesh m,double t,Point* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=nodes*m.links.count)return;
    auto x=m.layer(k/nodes).point(k/nodes,k%nodes);
    if constexpr(mode==Mode::Spatial) {
        auto s=manufactured(x,t);
        if constexpr(initial) u[k]=s.velocity;
        else u[k]=u[k]+s.forcing;
    } else {
        double y=x.y*(2.-x.y),a=mode==Mode::Steady ? 1. : sin(11*t+.3);
        if constexpr(initial) u[k]={a*y,0.,.4*a*y};
        else {
            double acc=11*cos(11*t+.3)*y+2*viscosity*a;
            u[k]=u[k]+Point{acc,0.,.4*acc};
        }
    }
}
template<Mode mode> void add(Mesh m,double t,Point* a) {
    exact<mode,false><<<blocks(m.links.count*nodes),threads>>>(m,t,a);
}
template<class T> std::vector<T> read(const T* p,int n) {
    std::vector<T> v(n);
    gpu::check(cudaMemcpy(v.data(),p,v.size()*sizeof(T),cudaMemcpyDeviceToHost),"test data");
    return v;
}
struct Errors {double u,p,tau,shearImpulse=0.,normalImpulse=0.,firstNormal=0.;};
// Independent volume/face quadrature off the GLL nodes, to distinguish
// interpolation error from collocation error. We integrate the represented
// polynomial itself, not a new interpolation of the pointwise errors.
Errors offNode(Mesh m,const std::vector<Layer>& layers,const std::vector<Point>& velocity,
               const std::vector<Pressure>& q,double dt,double a,double amp) {
    constexpr double x[]={.06943184420297371,.33000947820757187,.6699905217924281,.9305681557970262};
    constexpr double w[]={.17392742256872693,.32607257743127307,.32607257743127307,.17392742256872693};
    double vShape[64][27],pShape[64][8],wallShape[2][64][27];
    for(int i=0;i<64;i++) {
        double tx=x[i%4],ty=x[i/4%4],tz=x[i/16];
        for(int j=0;j<nodes;j++)
            vShape[i][j]=basis(j%3,tx)*basis(j/3%3,ty)*basis(j/9,tz);
        // Evaluate the cubic directly in inward distance. This check
        // does not use the solver's nodal derivative or bubble formula.
        for(int top=0;top<2;top++) {
            double s=top?1.-ty:ty;
            double shape[]={1.+s*s*(6*s-7),8*s*s*(1.-s),s*s*(2*s-1.)};
            for(int j=0;j<nodes;j++) {
                int b=j/3%3;
                wallShape[top][i][j]=basis(j%3,tx)*shape[top ? 2-b : b]*basis(j/9,tz);
            }
        }
        for(int j=0;j<8;j++)
            pShape[i][j]=(j&1 ? rt3*(2*tx-1) : 1.)*(j&2 ? rt3*(2*ty-1) : 1.)*(j&4 ? rt3*(2*tz-1) : 1.);
    }
    // Differentiate the interpolant through four interior observations
    // at either boundary. No use of the solver's wall derivative here.
    double slope[2][4]{};
    for(int top=0;top<2;top++)for(int i=0;i<4;i++)for(int j=0;j<4;j++)if(j!=i) {
        double r=1./(x[i]-x[j]);
        for(int k=0;k<4;k++)if(k!=i && k!=j)r*=(top-x[k])/(x[i]-x[k]);
        slope[top][i]+=r;
    }
    double du=0,un=0,dp=0,pn=0,ds=0,sn=0,dv=0,vn=0,normalSlope=0;
    for(int c=0;c<m.links.count;c++) {
        auto cell=layers[m.layerIndex(c)];
        auto lo=cell.point(c,0);
        double dvdy[16]{};
        for(int i=0;i<64;i++) {
            int j=i%4,k=i/4%4,l=i/16;
            double X=lo.x+cell.h.x*x[j],Y=lo.y+cell.h.y*x[k],Z=lo.z+cell.h.z*x[l];
            double sx=sin(X),cx=cos(X),sz=sin(Z),cz=cos(Z),b=Y*(2.-Y);
            double vol=cell.volume*w[j]*w[k]*w[l];
            Point truth{4*b*(1.-Y)*sx*cz,-2*b*b*cx*cz,4*b*(1.-Y)*cx*sz};
            for(int d=0;d<3;d++) {
                double u=0;
                auto shape=d==1 && cell.wall && m.layout.cubicNormal ?
                           wallShape[cell.wall>0][i] : vShape[i];
                for(int z=0;z<nodes;z++)u+=velocity[nodes*c+z][d]*shape[z];
                du+=vol*std::pow(u-a*truth[d],2);
                un+=vol*std::pow(a*truth[d],2);
                if(d==1 && cell.wall) {
                    dv+=vol*std::pow(u-a*truth[d],2);
                    vn+=vol*std::pow(a*truth[d],2);
                    double& g=dvdy[j+4*l];
                    g+=slope[cell.wall>0][k]*u/cell.h.y;
                    if(k==3)normalSlope+=cell.h.x*cell.h.z*w[j]*w[l]*g*g;
                }
            }
            double p=0,ref=amp*sx*sz*(Y-1);
            for(int z=0;z<8;z++)p+=q[c].v[z]*pShape[i][z];
            dp+=vol*std::pow(1.5*p/dt-ref,2);
            pn+=vol*ref*ref;
            if(cell.wall && k==0) for(int d:{0,2}) {
                double grad=0;
                for(int z=0;z<nodes;z++)grad+=basis(z%3,x[j])*basis(z/9,x[l])*
                    deriv(cell.wall+1,z/3%3)*velocity[nodes*c+z][d]/cell.h.y;
                double refGrad=8*a*(d==0?sx*cz:cx*sz);
                double area=cell.h.x*cell.h.z*w[j]*w[l];
                ds+=area*std::pow(grad-refGrad,2);
                sn+=area*refGrad*refGrad;
            }
        }
    }
    double rms=sqrt(normalSlope/(2*m.layout.lx*m.layout.lz));
    std::cout<<"wall_dvdy_rms="<<rms<<'\n';
    if(m.layout.cubicNormal)require(rms<1.e-11,"wall-normal kinematic constraint");
    return {sqrt(du/un),sqrt(dp/pn),sqrt(ds/sn),0.,0.,sqrt(dv/vn)};
}

template<Mode mode>
Errors test(Layout l,int steps,double duration,Errors* gauss=nullptr) {
    Physics<double> phys{viscosity,0.,{},duration/steps,add<mode>};
    if constexpr(mode==Mode::Steady) {
        phys.drive={2*viscosity,0,.8*viscosity};
        phys.source=nullptr;
        phys.cw=.5; // pure shear must not generate an eddy viscosity
    }
    Solver<double> flow(l,phys);
    auto m=flow.mesh();
    int n=l.count(),total=nodes*n;
    gpu::DeviceArray<Point> seed(total);
    exact<mode,true><<<blocks(total),threads>>>(m,0.,seed.data());
    flow.initialize(seed.data());
    gpu::DeviceArray<Point> impulse(l.wallNodes());
    flow.advance(steps,{impulse.data(),impulse.size()});
    auto loads=impulse.download();
    auto layers=read(m.layers,l.layers());
    auto v=read(flow.velocity(),total);
    auto q=read(flow.impulse(),n);
    auto stress=read(flow.stress(),total);
    long double du=0,norm=0,dp=0,pnorm=0,dtau=0,tnorm=0;
    double a=mode==Mode::Spatial ? .2*cos(3*duration) : mode==Mode::Steady ? 1. : sin(11*duration+.3);
    double amp=.125*sin(1+2*(duration-.5*phys.dt));
    double beta=mode==Mode::Spatial ? .2*sin(3*duration)/3 :
                mode==Mode::Steady ? duration : (cos(.3)-cos(11*duration+.3))/11;
    double gamma=mode==Mode::Spatial ? .125*(cos(1.)-cos(1.+2*duration))/2 : 0.;
    // Remove one spatially constant pressure gauge over both plates.
    double gauge=0,di=0,ni=0,dj=0,nj=0;
    for(int i=0;i<l.wallNodes();i++)
        gauge+=(i<l.wallNodes()/2?-1.:1.)*weight(i%3)*weight(i/3%3)*loads[i].y/(8*l.plane());
    for(int c=0;c<n;c++) {
        auto cell=layers[m.layerIndex(c)];
        for(int j=0;j<nodes;j++) {
            int k=c*nodes+j;
            auto x=cell.point(c,j);
            double sx=sin(x.x),cx=cos(x.x),sz=sin(x.z),cz=cos(x.z),y=x.y*(2.-x.y);
            Point truth=mode==Mode::Spatial ?
                Point{4*y*(1-x.y)*sx*cz,-2*y*y*cx*cz,4*y*(1-x.y)*cx*sz} :
                Point{y,0.,.4*y};
            for(int i=0;i<3;i++) {
                if(cell.fixed(j))closeTo(v[k][i],0.,0.,"plate velocity");
                du+=mass(j)*cell.volume*std::pow(v[k][i]-a*truth[i],2);
                norm+=mass(j)*cell.volume*std::pow(a*truth[i],2);
            }
            if(mode==Mode::Spatial) {
                double ph=0;
                for(int b=0;b<8;b++) {
                    double w=1;
                    for(int d=0;d<3;d++) if(b&(1<<d))w*=rt3*(coordinate(j,d)-1.);
                    ph+=w*q[c].v[b];
                }
                ph*=1.5/phys.dt;
                double p=amp*(x.y-1)*sx*sz;
                dp+=mass(j)*cell.volume*std::pow(ph-p,2);
                pnorm+=mass(j)*cell.volume*p*p;
            }
            if(cell.fixed(j)) {
                double h=cell.h.x*cell.h.z*weight(j%3)*weight(j/9);
                int slot=(cell.wall>0?l.wallNodes()/2:0)+9*(c-cell.first)+3*(j/9)+j%3;
                double normal=gamma*sx*sz;
                dj+=h*std::pow(loads[slot].y-cell.wall*gauge-normal,2);
                nj+=h*normal*normal;
                Point tau=mode==Mode::Spatial ? Point{8*sx*cz,0,8*cx*sz} :
                                                  Point{-2.*cell.wall,0,-.8*cell.wall};
                for(int i:{0,2}) {
                    double actual=i==0 ? stress[k].tau.xy : stress[k].tau.yz;
                    dtau+=h*std::pow(actual-viscosity*a*tau[i],2);
                    tnorm+=h*std::pow(viscosity*a*tau[i],2);
                    double truth=-cell.wall*viscosity*beta*tau[i];
                    di+=h*std::pow(loads[slot][i]-truth,2);
                    ni+=h*truth*truth;
                }
            }
        }
    }
    Errors e{sqrt(double(du/norm)),pnorm>0?sqrt(double(dp/pnorm)):0.,sqrt(double(dtau/tnorm)),
             sqrt(di/ni),sqrt(nj>0?dj/nj:dj)};
    std::cout<<"mode="<<int(mode)<<" elements="<<n<<" steps="<<steps<<" dt="<<phys.dt
             <<" velocity="<<e.u<<" pressure="<<e.p<<" wall="<<e.tau
             <<" shear_impulse="<<e.shearImpulse<<" normal_impulse="<<e.normalImpulse<<'\n';
    if(gauss) {
        *gauss=offNode(m,layers,v,q,phys.dt,a,amp);
        std::cout<<"gauss_u="<<gauss->u<<" gauss_p="<<gauss->p<<" gauss_tau="<<gauss->tau
                 <<" first_normal="<<gauss->firstNormal<<'\n';
    }
    return e;
}
void tangentTest(bool cubic) {
    Layout l{4,3,2,1,2,1.2};
    l.cubicNormal=cubic;
    int n=l.count()*nodes;
    std::vector<Tangent> input(n);
    std::mt19937 rng(7329);
    std::uniform_real_distribution<double> rnd(-1.,1.);
    for(auto& p:input)for(int i=0;i<3;i++)p[i]={rnd(rng),rnd(rng)};
    gpu::DeviceArray<Tangent> seed;
    seed.upload(input);
    Solver<Dual> ad(l,{{viscosity,.003},{.5,.02},{{.1,.7},0.,0.},.0005});
    ad.initialize(seed.data());
    gpu::DeviceArray<Tangent> buffer(l.wallNodes());
    ad.advance(4,{buffer.data(),buffer.size()});
    auto y=read(ad.velocity(),n);
    auto load=buffer.download();
    auto perturb=[&](double h) {
        std::vector<Point> field(n);
        for(int k=0;k<n;k++) for(int j=0;j<3;j++)field[k][j]=input[k][j].v+h*input[k][j].d;
        gpu::DeviceArray<Point> init;
        init.upload(field);
        Solver<double> q(l,{viscosity+.003*h,.5+.02*h,{.1+.7*h,0,0},.0005});
        q.initialize(init.data());
        gpu::DeviceArray<Point> impulse(l.wallNodes());
        q.advance(4,{impulse.data(),impulse.size()});
        return std::pair{read(q.velocity(),n),impulse.download()};
    };
    for(double h:{1.e-5,1.e-6}) {
        auto lo=perturb(-h),hi=perturb(h);
        auto error=[&](const auto& dual,const auto& left,const auto& right) {
            double err=0,norm=0;
            for(std::size_t k=0;k<dual.size();k++)for(int j=0;j<3;j++) {
                double d=(right[k][j]-left[k][j])/(2*h);
                err+=std::pow(dual[k][j].d-d,2); norm+=d*d;
            }
            return sqrt(err/norm);
        };
        double vel=error(y,lo.first,hi.first),wall=error(load,lo.second,hi.second);
        std::cout<<"h="<<h<<" tangent_rel="<<vel<<" impulse_tangent_rel="<<wall<<'\n';
        if(h<2.e-6)require(vel<1.e-6 && wall<1.e-6,"channel tangent");
    }
}
void spatialTest(bool cubic,int maxRefinement) {
    std::cout<<"cubic_normal="<<cubic<<'\n';
    Errors prev{},lastGauss{};
    for(int r=1;r<=maxRefinement;r*=2) {
        Layout g{4*r,4*r,2*r,r,2,exp(.5/(4*r)),2*pi,2*pi};
        g.cubicNormal=cubic;
        Errors gauss;
        auto e=test<Mode::Spatial>(g,std::max(20*r,10*r*r),.06,&gauss);
        if(r>1) std::cout<<"orders "<<log2(prev.u/e.u)<<' '<<log2(prev.p/e.p)<<' '<<log2(prev.tau/e.tau)<<'\n';
        if(r>=4) require(prev.u/e.u>3.6 && prev.p/e.p>2 && prev.tau/e.tau>2.8,"spatial orders");
        if(r>=4) require(prev.shearImpulse/e.shearImpulse>2.8 && prev.normalImpulse/e.normalImpulse>2.8,
                         "wall impulse orders");
        if(r>=4) require(lastGauss.u/gauss.u>3.6 && lastGauss.p/gauss.p>2 && lastGauss.tau/gauss.tau>2.8,
                         "off-node spatial orders");
        if(r>=4) require(gauss.firstNormal<lastGauss.firstNormal,"first-layer normal error");
        prev=e;
        lastGauss=gauss;
    }
    tangentTest(cubic);
}
}
int main(int argc,char**) {
    std::cout<<std::setprecision(10)<<std::unitbuf;
    Layout l{5,4,2,2,2,1.25};
    auto steady=test<Mode::Steady>(l,20,.04);
    require(steady.u<1.e-11 && steady.tau<1.e-10 && steady.shearImpulse<1.e-10 &&
            steady.normalImpulse<1.e-10,"steady pressure-driven shear");
    double last=0.;
    for(int steps:{40,80,160}) {
        auto e=test<Mode::Temporal>(l,steps,.1);
        if(last)require(last/e.u>6.5,"temporal order");
        last=e.u;
    }
    for(bool cubic:{false,true})spatialTest(cubic,argc>1?8:4);
}
