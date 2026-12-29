#include "fixture.cuh"
#include "three/sharp/advance.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>

using namespace sharp_test;
using arborflow::Dual;
namespace {
constexpr double nu=.001,timeStep=.00002;

template<class T> struct Problem {
    T lo,hi,speed,gravity,mean;
    __device__ Vec<T> velocity(Vec<T> x,double t) const {
        T u=(x.z-lo)*(hi-x.z)*speed*(1.+.2*t);
        return {u,-.3*u,0.};
    }
    __device__ Vec<T> rate(Vec<T> x,double) const {
        T a=.2*(x.z-lo)*(hi-x.z)*speed;
        return {a,-.3*a,0.};
    }
    __device__ Vec<T> force(Vec<T> x,double t) const {
        T a=2.*nu*speed*(1.+.2*t);
        return rate(x,t)+Vec<T>{a,-.3*a,gravity};
    }
};

template<class T> struct Side {
    SlabMesh<T> mesh;
    Aggregates<T> groups;
    ModalSpace<T> modal;
    arborflow::three::sharp::Gradient<T> gradient;
    gpu::DeviceArray<T> positions;
    Coupling<T> op;
    Side(octree::OcTreeDeviceView tree,mesh3d::FacePatchView3D patches,Vec<T> n,const std::vector<T>& cuts) {
        positions.upload(cuts);
        Slab<T> slab{n,positions.data(),int(cuts.size()-1)};
        auto pieces=mesh.build(tree,patches,slab);
        auto part=groups.build(tree,slab,pieces);
        op=gradient.build(modal.build(part,slab,{1.,0.,0.},1,true),true);
    }
};
struct Summary {
    double area=0.,dArea=0.,force[3]{},derivative[3]{};
    double shear=0.,pressure=0.,slope=0.,free=0.,wall=0.,dBalance=0.;
    int count=0;
};

template<class T>
Summary measure(const Side<T>& side,const Loads<T>& load,Problem<T> p,Boundary membrane) {
    auto m=side.op.space.domain;
    auto f=copy(m.mesh.faces,m.mesh.faceCount);
    auto b=copy(load.cells(),m.count);
    auto x=copy(load.faces(),m.mesh.faceCount);
    auto groups=copy(m.groups,m.count);
    Summary o;
    for(int i=0;i<m.count;i++)for(int d=0;d<3;d++) {
        auto& row=b[i];
        Dual a=row.body[d],u=row.rate[d],c=row.openFlux[d],w=row.wall[d];
        double gap=std::abs(a.v-u.v-c.v-w.v);
        if(groups[i].wall)o.wall=std::max(o.wall,gap);
        else o.free=std::max(o.free,gap);
        o.dBalance=std::max(o.dBalance,std::abs(a.d-u.d-c.d-w.d));
    }
    Dual lo=p.lo,hi=p.hi,speed=p.speed,gravity=p.gravity,mean=p.mean;
    double exact=nu*(hi.v-lo.v)*speed.v*(1.+.2*timeStep);
    for(int i=0;i<m.mesh.faceCount;i++) {
        if(f[i].boundary!=membrane)continue;
        double sign=membrane==Boundary::Upper ? 1.:-1.;
        Dual a=f[i].area,q=x[i].pressure,g=x[i].normalDerivative;
        o.count++;
        o.area+=a.v;o.dArea+=a.d;
        o.pressure=std::max(o.pressure,std::abs(q.v-mean.v-sign*.5*(hi.v-lo.v)*gravity.v));
        o.slope=std::max(o.slope,std::abs(g.v-sign*gravity.v));
        for(int d=0;d<3;d++) {
            Dual shear=x[i].shear[d],flux=x[i].flux[d];
            double target=d==0?exact:d==1?-.3*exact:0.;
            o.shear=std::max(o.shear,std::abs(shear.v-target));
            o.force[d]+=flux.v;
            o.derivative[d]+=flux.d;
        }
    }
    std::cout<<"side="<<(membrane==Boundary::Upper ? "below":"above")
             <<" groups="<<m.count<<" faces="<<o.count<<" area="<<o.area<<" p="<<o.pressure
             <<" dpdn="<<o.slope<<" shear="<<o.shear<<" free="<<o.free
             <<" wall="<<o.wall<<" d_balance="<<o.dBalance<<'\n';
    require(o.count>0 && o.free<1.e-9 && o.wall<1.e-9 && o.dBalance<1.e-7,"local momentum balance");
    require(o.pressure<1.e-8 && o.slope<1.e-6 && o.shear<1.e-9,"local membrane loads");
    return o;
}

template<class T>
Summary run(int roots,Vec<T> normal,T lo,T mid,T hi,T speed,T pressure) {
    octree::OcTreeData tree({{0,0,0},{1,1,1}},{1./roots,1./roots,1./roots});
    auto g=tree.deviceView();
    gpu::DeviceArray<std::uint8_t> flags(g.count);
    split<<<blocks(g.count),threads>>>(g,flags.data());
    tree.splitLeaves(flags.data());tree.balance();g=tree.deviceView();
    mesh3d::FacePatches3D patches;
    auto table=patches.build(g);
    // Independent pressures on two disconnected fluids. Both use the same
    // tree, patch table and exact plane. No mesh-sized gap is inserted.
    auto blend=[](T a,T b,double t) {
        if constexpr(std::is_same_v<T,double>)return (1.-t)*a+t*b;
        else return Dual{(1.-t)*a.v+t*b.v,(1.-t)*a.d+t*b.d};
    };
    Side<T> below(g,table,normal,{lo,blend(lo,mid,.28),blend(lo,mid,.73),mid});
    Side<T> above(g,table,normal,{mid,blend(mid,hi,.33),blend(mid,hi,.78),hi});
    Problem<T> lower{lo,mid,speed,.37,pressure},upper{mid,hi,-1.4,-.24,-.62};
    Advance<T> a(below.op,{nu,.5}),b(above.op,{nu,.5});
    a.initialize(lower,0.);b.initialize(upper,0.);
    a.step(lower,0.,timeStep);b.step(upper,0.,timeStep);
    Loads<T> x,y;
    a.pressure(lower,timeStep,&x,lower.mean);
    b.pressure(upper,timeStep,&y,upper.mean);
    auto l=measure(below,x,lower,Boundary::Upper);
    auto r=measure(above,y,upper,Boundary::Lower);
    closeTo(l.area,r.area,1.e-12,"membrane area");
    closeTo(l.dArea,r.dArea,1.e-10,"membrane area derivative");
    if constexpr(std::is_same_v<T,double>) {
        auto state=copy(b.velocity(),above.op.space.domain.count*nodes);
        auto upperLoads=copy(y.faces(),above.op.space.domain.mesh.faceCount);
        a.pressure(lower,timeStep,&x,lower.mean+1.);
        auto shifted=Problem<T>{lo,mid,speed,.37,pressure+1.};
        auto shift=measure(below,x,shifted,Boundary::Upper);
        closeTo(shift.force[2]-l.force[2],l.area,1.e-11,"imposed pressure datum");
        lower.speed=-3.;
        a.initialize(lower,0.);
        a.step(lower,0.,timeStep);
        a.pressure(lower,timeStep,&x,lower.mean);
        b.pressure(upper,timeStep,&y,upper.mean);
        auto after=copy(b.velocity(),state.size());
        auto result=copy(y.faces(),upperLoads.size());
        for(std::size_t i=0;i<state.size();i++)for(int j=0;j<3;j++)
            require(state[i][j]==after[i][j],"velocity leaked through membrane");
        for(std::size_t i=0;i<result.size();i++)for(int j=0;j<3;j++)
            require(upperLoads[i].flux[j]==result[i].flux[j],"loads leaked through membrane");
    }
    for(int j=0;j<3;j++) {
        l.force[j]+=r.force[j];
        l.derivative[j]+=r.derivative[j];
    }
    return l;
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(10);
    double a=1./sqrt(69.),lo=.407,mid=.6213,hi=.8791;
    auto ad=run<Dual>(3,{{a,8*a},2*a,{8*a,-a}},{lo,.015},{mid,.07},{hi,-.05},{1.8,.6},{.8,-.11});
    double area=1./(8.*a),dp=.8+.62+.5*(.37*(mid-lo)-.24*(hi-mid));
    double total=nu*(1.+.2*timeStep)*(1.8*(mid-lo)-1.4*(hi-mid));
    closeTo(ad.area,area,1.e-12,"physical area");
    closeTo(ad.dArea,area/8.,1.e-10,"physical area derivative");
    closeTo(ad.force[0],total*area,1.e-9,"net shear");
    closeTo(ad.force[2],dp*area,1.e-9,"pressure jump");
    for(double h:{1.e-5,2.e-6}) {
        auto solve=[&](double t) {
            return run<double>(3,{a*(cos(t)+8.*sin(t)),2*a,a*(8.*cos(t)-sin(t))},
                               lo+.015*t,mid+.07*t,hi-.05*t,1.8+.6*t,.8-.11*t);
        };
        auto l=solve(-h),r=solve(h);
        double error=0.;
        for(int i=0;i<3;i++)error=std::max(error,std::abs(ad.derivative[i]-(r.force[i]-l.force[i])/(2*h)));
        std::cout<<"h="<<h<<" pressure_jump="<<ad.force[2]/area<<" shear="<<ad.force[0]/area
                 <<" d_force_error="<<error<<'\n';
        require(error<1.e-6,"membrane load derivative");
    }
    if(argc>1)for(int d=0;d<3;d++)for(int sign:{-1,1})for(double offset:{-.04,.017}) {
        Point n{};
        n[d]=sign*8.*a;n[(d+1)%3]=a;n[(d+2)%3]=-2.*a;
        double z=.5*(n.x+n.y+n.z)+offset;
        auto result=run<double>(3,n,z-(mid-lo),z,z+(hi-mid),1.8,.8);
        closeTo(result.area,area,1.e-12,"rotated area");
        closeTo(result.force[0],total*area,1.e-9,"rotated shear");
        closeTo(result.force[2],dp*area,1.e-9,"rotated pressure jump");
        std::cout<<"axis="<<d<<" sign="<<sign<<" offset="<<offset<<" ok\n";
    }
}
