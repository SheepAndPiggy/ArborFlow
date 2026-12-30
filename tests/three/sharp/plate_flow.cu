#include "plate_fixture.cuh"
#include "three/sharp/advance.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>

using namespace sharp_test;
namespace {
constexpr double nu=.002,head=.73,normal=-.21,slope=.034,drive=.8;

// Material coordinates (chord, span, normal). On the aligned tree the
// triangular pressure jump and the two quadratic through-flows have
// their knots on root planes. Both are exactly representable there.
template<class T> struct Solution {
    T centre,level;
    bool jump;
    __device__ T clearance(T x) const {
        if(!jump || fabs(value(x))<=.25)return 0.;
        return value(x)>0.?x-.25:x+.25;
    }
    __device__ Vec<T> velocity(Vec<T> p,double t) const {
        T x=p.x-centre,d=p.z-level,a=.23+.037*t,b=clearance(x);
        return {a*(x-.031)*d,-.12*d,drive*b*b-.5*a*d*d};
    }
    __device__ Vec<T> rate(Vec<T> p,double) const {
        T x=p.x-centre,d=p.z-level;
        return {.037*(x-.031)*d,0.,-.5*.037*d*d};
    }
    __device__ Vec<T> force(Vec<T> p,double t) const {
        T x=p.x-centre,d=p.z-level,a=.23+.037*t,b=clearance(x);
        auto u=velocity(p,t);
        double gx=slope;
        if(jump && fabs(value(x))<.25)
            gx-=head*(value(x)>0.?1.:-1.)*(value(d)>0.?1.:-1.);
        return rate(p,t)+Vec<T>{a*(d*u.x+(x-.031)*u.z)+gx,-.12*u.z,
                   2.*drive*b*u.x-a*d*u.z+normal+nu*(a-(value(b)!=0.?2.*drive:0.))};
    }
};

template<class T> struct Differences {
    Vec<T> velocity,shear;
    T p,dn,dv;
};

template<class T>
__global__ void compare(Space<T> s,const Field<T>* field,const FaceLoad<T>* loads,
                        Solution<T> data,double t,Differences<T>* errors) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto& m=s.domain.mesh;
    if(i>=m.count+m.faceCount)return;
    Differences<T> error{};
    bool volume=i<m.count;
    auto& f=m.faces[volume?0:i-m.count];
    bool wall=f.boundary==Boundary::Upper || f.boundary==Boundary::Lower;
    if(volume || wall) {
        int piece=volume?i:(f.left<0?f.right:f.left);
        auto pos=volume?m.cells[piece].centre:f.centre;
        int c=s.domain.group[piece];
        auto& a=s.mass[c];
        auto q=evaluate(field[c],a.chart.local(pos),directions(a.chart,*s.frame),a.cubic);
        auto point=s.frame->project(pos);
        error.velocity=q.u-data.velocity(point,t);
        if(!volume) {
            auto& w=loads[i-m.count];
            T x=point.x-data.centre;
            double side=f.boundary==Boundary::Lower?1.:-1.;
            T pressure=slope*x;
            if(data.jump)pressure=pressure+side*head*(.25-(value(x)>0.?x:-x));
            error.p=w.pressure-pressure;
            error.dn=w.normalDerivative+normal*side;
            error.shear=w.shear-Vec<T>{(.23+.037*t)*(x-.031),-.12,0.}*(nu*side);
            error.dv=q.grad.col[2].z;
        }
    }
    errors[i]=error;
}

template<class T>
void solve(int n,int axis,bool jump,bool skew=false) {
    double offset=jump?0.:.0137;
    PlateGrid<T> g(n,axis,jump?0.:.371,offset,jump?.5:.467,1,.029,0.,skew);
    Aggregates<T> ag;
    auto part=ag.build(g.tree.deviceView(),g.layers,g.fluid,.2);
    ModalSpace<T> modal;
    auto s=modal.build(part,g.layers,g.plate.tangent,0,true);
    arborflow::three::sharp::Gradient<T> matrix;
    auto op=matrix.build(s,!jump);
    Solution<T> data{g.centre,g.level,jump};
    Advance<T> flow(op,{nu,0.});
    flow.initialize(data,0.);
    flow.enablePressurePrediction();
    auto& m=part.mesh;
    auto cells=copy(m.cells,m.count);
    auto faces=copy(m.faces,m.faceCount);
    auto groups=copy(part.groups,part.count);
    auto owner=copy(part.group,m.count);
    auto links=copy(op.link,op.blocks);
    auto start=copy(op.start,part.count+1);
    for(int i=0;i<m.faceCount;i++)if(faces[i].boundary==Boundary::Lower ||
                                        faces[i].boundary==Boundary::Upper) {
        auto& f=faces[i];
        int c=owner.at(f.left<0?f.right:f.left);
        for(int j=start[c];j<start[c+1];j++)
            require(std::abs(links[j].incidence)!=i+1,"wall entered pressure stencil");
    }
    gpu::DeviceArray<Field<T>> field(part.count);
    gpu::DeviceArray<Differences<T>> delta(m.count+m.faceCount);
    Loads<T> loads;
    double t=0.;
    using Clock=std::chrono::steady_clock;
    Clock::time_point startStep;
    for(int it=0;it<=4;it++) {
        if(it==1)startStep=Clock::now();
        if(it) {
            flow.step(data,t,.00002);
            t+=.00002;
        }
        if(it && it!=4)continue;
        gpu::check(cudaDeviceSynchronize(),"advance plate");
        double ms=it?std::chrono::duration<double,std::milli>(Clock::now()-startStep).count()/it:0.;
        auto mean=seed<T>(-normal*offset,.031*normal);
        flow.pressure(data,t,&loads,mean);
        reconstruct(s,flow.velocity(),field.data());
        compare<<<blocks(m.count+m.faceCount),threads>>>(s,field.data(),loads.faces(),data,t,delta.data());
        auto diff=delta.download();
        auto surface=copy(loads.faces(),m.faceCount);
        auto flux=copy(flow.exchanges(),m.faceCount);
        auto balance=copy(loads.cells(),part.count);
        double u=0.,p=0.,dn=0.,tau=0.,tangent=0.,free=0.,drop=0.,inflow=0.,penetration=0.;
        auto check=[&](double& peak,Dual v) {
            require(std::isfinite(v.v+v.d),"nonfinite finite-plate field");
            peak=std::max(peak,std::abs(v.v));
            tangent=std::max(tangent,std::abs(v.d));
        };
        for(auto& e:diff) {
            for(int k=0;k<3;k++) {check(u,e.velocity[k]);check(tau,e.shear[k]);}
            check(p,e.p);check(dn,e.dn);check(penetration,e.dv);
        }
        for(int j=0;j<part.count;j++)if(!groups[j].wall)for(int k=0;k<3;k++) {
            auto& b=balance[j];
            free=std::max(free,std::abs(Dual(b.body[k]).v-Dual(b.openFlux[k]).v-Dual(b.rate[k]).v));
        }
        for(int i=0;i<m.faceCount;i++) {
            auto& f=faces[i];
            if(f.boundary==Boundary::Lower || f.boundary==Boundary::Upper) {
                check(penetration,flux[i].mass);
                drop+=(f.boundary==Boundary::Lower?1.:-1.)*Dual(surface[i].pressure).v*Dual(f.area).v;
            } else if(f.left>=0 && f.right>=0) {
                int l=cells[f.left].layer,r=cells[f.right].layer;
                if(std::min(l,r)==2 && std::max(l,r)==3)
                    inflow+=(l<r?1.:-1.)*Dual(flux[i].mass).v;
            }
        }
        std::cout<<"axis="<<axis<<" jump="<<jump<<" skew="<<skew<<" groups="<<part.count<<" cells="<<m.count
                 <<" step="<<it<<" u="<<u<<" p="<<p<<" dpdn="<<dn<<" shear="<<tau<<" dv="<<penetration
                 <<" pressure_jump_integral="<<drop<<" aperture_flow="<<inflow
                 <<" free="<<free<<" tangent="<<tangent<<" step_ms="<<ms<<'\n';
        require(u<1.e-8 && p<1.e-7 && dn<1.e-5 && tau<1.e-8 && penetration<1.e-10 &&
                free<1.e-10 && tangent<1.e-5,"plate solution or traction");
        closeTo(drop,jump?head*.125:0.,1.e-8,"integrated pressure jump");
        closeTo(inflow,jump?2.*drive*.25*.25*.25/3.:0.,1.e-9,"apertures did not transmit flow");
    }
}
}

int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    for(int axis:{2,1,0})solve<double>(4,axis,true);
    solve<double>(5,2,false);
    solve<Dual>(5,2,false);
    solve<Dual>(5,2,false,true);
}
