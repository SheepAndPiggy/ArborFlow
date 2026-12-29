#include "regions.cuh"
#include "three/sharp/translation.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>

using namespace sharp_test;
using arborflow::Dual;
namespace {
constexpr double low=.475,high=.816,nu=.0008,period=.032,omega=2.*pi/period;
constexpr double q=.1203858530857692; // 1/sqrt(69)
constexpr double l=.44721359549995794;
template<class T> struct Oscillation {
    T amplitude;
    double speed;
    double phase=0.;
    __device__ Translation<T> pose(double t) const {
        T d=amplitude*sin(omega*t+phase);
        return {{0.,0.,d},{0.,0.,amplitude*(omega*cos(omega*t+phase))},{0.,0.,d*(-omega*omega)}};
    }
    __device__ Vec<T> velocity(Vec<T> x,double t) const {
        T s=q*(x.x+2.*x.y+8.*x.z);
        return pose(t).velocity+Vec<T>{2.*l,-l,0.}*((s-low)*(high-s)*speed);
    }
    __device__ Vec<T> rate(Vec<T>,double t) const {return pose(t).acceleration;}
    __device__ Vec<T> force(Vec<T>,double) const {return Vec<T>{2.*l,-l,0.}*(2.*nu*speed);}
};

template<class T>
__global__ void pointError(MovingView<T> f,const Field<T>* field,Oscillation<T> data,double t,Vec<T>* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.space.domain.mesh.count)return;
    auto& cell=f.space.domain.mesh.cells[i];
    int c=f.space.domain.group[i];
    auto& a=f.space.mass[c];
    auto x=cell.centre;
    auto s=evaluate(field[c],a.chart.local(x),a.chart.grad,a.cubic);
    auto y=f.position(x)-f.current->position;
    error[i]=f.velocity(s.u)-data.velocity(y,t);
}

struct Metrics {
    double velocity=0.,pressure=0.,grad=0.,shear=0.,dVelocity=0.,dPressure=0.,dShear=0.;
    double momentum=0.,jump=0.,energy=0.;
    int minGroups=INT_MAX,maxGroups=0;
};
template<class T>
double inspect(TranslatingSlab<T>& flow,Oscillation<T> data,Loads<T>& loads,
               gpu::DeviceArray<Field<T>>& field,gpu::DeviceArray<Vec<T>>& error,Metrics& m) {
    auto f=flow.view();
    auto mesh=f.space.domain.mesh;
    int n=f.space.domain.count;
    m.minGroups=std::min(m.minGroups,n);m.maxGroups=std::max(m.maxGroups,n);
    field.resizeDiscard(n);error.resizeDiscard(mesh.count);
    reconstruct(f.space,f.relative,field.data());
    pointError<<<blocks(mesh.count),threads>>>(f,field.data(),data,flow.time(),error.data());
    for(auto u:error.download())for(int d=0;d<3;d++) {
        Dual v=u[d];
        m.velocity=std::max(m.velocity,std::abs(v.v));
        m.dVelocity=std::max(m.dVelocity,std::abs(v.d));
    }
    flow.pressure(data,loads);
    auto face=copy(mesh.faces,mesh.faceCount);
    auto trace=copy(loads.faces(),mesh.faceCount);
    auto pose=copy(f.current,1).front(),anchor=copy(f.origin,1).front();
    Dual a=pose.acceleration.z,r=anchor.position.z;
    double phase=omega*flow.time()+data.phase;
    Dual amplitude=data.amplitude;
    closeTo(Dual(pose.position.z).v,amplitude.v*std::sin(phase),1.e-13,"displacement");
    closeTo(Dual(pose.velocity.z).v,amplitude.v*omega*std::cos(phase),1.e-11,"wall velocity");
    closeTo(a.d,-omega*omega*amplitude.d*std::sin(phase),1.e-10,"acceleration tangent");
    double centre=(.5*(high+low)-1.5*q)/(8.*q);
    double average=0.,area=0.;
    for(int i=0;i<mesh.faceCount;i++) {
        auto& b=face[i];
        if(b.boundary!=Boundary::Lower && b.boundary!=Boundary::Upper)continue;
        auto& s=trace[i];
        Dual p=s.pressure,z=b.centre.z,g=s.normalDerivative;
        double sign=b.boundary==Boundary::Lower?-1.:1.;
        m.pressure=std::max(m.pressure,std::abs(p.v+a.v*(z.v-r.v-centre)));
        m.grad=std::max(m.grad,std::abs(g.v+sign*(8.*q)*a.v));
        m.dPressure=std::max(m.dPressure,std::abs(p.d+a.d*(z.v-r.v-centre)+a.v*(z.d-r.d)));
        for(int j=0;j<2;j++) {
            Dual u=s.shear[j];
            double want=j==0 ? nu*data.speed*(high-low):0.;
            m.shear=std::max(m.shear,std::abs(u.v-want));
            m.dShear=std::max(m.dShear,std::abs(u.d));
        }
        if(sign>0.) {
            double w=Dual(b.area).v;
            average+=w*p.v;area+=w;
        }
    }
    require(area>0.,"missing upper wall");
    return average/area;
}

template<class T>
void run(int steps,int every,T amplitude,double speed,bool refine) {
    using Clock=std::chrono::steady_clock;
    Vec<T> normal{q,2.*q,8.*q};
    Stack<T> stack(2,1,normal,{low,.525,.751,high});
    auto tree=stack.tree.deviceView();
    TranslatingSlab<T> flow(stack.region.slab,{2.*l,-l,0.},1,{nu,.5},true,true);
    constexpr double phase=std::is_same_v<T,Dual> ? .193 : 0.;
    Oscillation<T> data{amplitude,speed,phase};
    auto table=stack.patches.build(tree);
    flow.initialize(tree,table,data);
    Metrics m;
    Loads<T> loads;
    gpu::DeviceArray<Field<T>> field;
    gpu::DeviceArray<Vec<T>> error;
    int events=0,count=0;
    double advance=0.,rezone=0.;
    double dt=period/steps;
    for(int i=1;i<=steps;i++) {
        auto start=Clock::now();
        flow.step(data,dt);
        gpu::check(cudaDeviceSynchronize(),"advance moving slab");
        advance+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        double p=inspect(flow,data,loads,field,error,m);
        if(every && i%every==0) {
            if(refine && i==steps/2) {
                flow.captureTree();
                gpu::DeviceArray<std::uint8_t> flags(tree.count);
                band<<<blocks(tree.count),threads>>>(tree,2,flags.data());
                stack.tree.splitLeaves(flags.data());stack.tree.balance();tree=stack.tree.deviceView();
                table=stack.patches.build(tree);
            }
            gpu::check(cudaDeviceSynchronize(),"start rezone");
            start=Clock::now();
            auto map=flow.rezone(tree,table,data);
            gpu::check(cudaDeviceSynchronize(),"finish rezone");
            rezone+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            count++;events+=map.contact;
            double after=inspect(flow,data,loads,field,error,m);
            m.jump=std::max(m.jump,std::abs(after-p));
            auto r=copy(flow.report(),1).front();
            for(int j=0;j<3;j++)m.momentum=std::max(m.momentum,std::abs(Dual(r.remainingGap[j]).v));
            m.energy=std::max(m.energy,std::abs(Dual(r.mappedEnergy).v-Dual(r.finalEnergy).v));
        }
    }
    std::cout<<"steps="<<steps<<" every="<<every<<" speed="<<speed<<" refine="<<refine
             <<" dual="<<std::is_same_v<T,Dual><<" groups="<<m.minGroups<<".."<<m.maxGroups
             <<" events="<<events<<" max_u="<<m.velocity<<" max_p="<<m.pressure<<" dpdn="<<m.grad
             <<" shear="<<m.shear<<" p_jump="<<m.jump<<" momentum="<<m.momentum<<" energy="<<m.energy
             <<" du="<<m.dVelocity<<" dp="<<m.dPressure<<" d_shear="<<m.dShear
             <<" ms_step="<<advance/steps<<" ms_rezone="<<(count?rezone/count:0.)<<'\n';
    require(m.velocity<1.e-8 && m.pressure<1.e-6 && m.grad<1.e-4 && m.shear<1.e-9,
            "moving analytic fields");
    require(m.jump<1.e-6 && m.momentum<1.e-9 && m.energy<1.e-10,"moving state jump");
    if constexpr(std::is_same_v<T,Dual>) {
        require(!events,"contact in trajectory tangent check");
        require(m.dVelocity<1.e-6 && m.dPressure<1.e-4 && m.dShear<1.e-6,"moving field tangent");
    }
    double t=flow.time();
    bool rejected=false;
    try {flow.step(Oscillation<T>{T(1.),speed},period/4.);}
    catch(const std::invalid_argument&){rejected=true;}
    require(rejected && flow.time()==t,"discontinuous pose accepted");
    rejected=false;
    try {flow.initialize(tree,table,Oscillation<T>{T(1.),speed},period/4.);}
    catch(const std::invalid_argument&){rejected=true;}
    require(rejected && flow.time()==t,"motion outside background accepted");
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    run<double>(16,1,.095,0.,false);
    run<double>(16,4,.095,1.,true);
    run<Dual>(16,4,{.095,.1},1.,false);
    if(argc>1)for(int every:{0,1,4,16})run<double>(64,every,.095,1.,false);
}
