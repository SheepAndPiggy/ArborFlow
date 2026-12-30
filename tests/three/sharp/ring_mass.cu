#include "ring_fixture.cuh"
#include "three/sharp/field.cuh"
#include "three/sharp/quadrature.cuh"
#include "check.hpp"
#include <iomanip>

using namespace sharp_test;
using arborflow::Dual;
namespace {
template<class T> struct Result {
    T volume,energy;
    Vec<T> mean;
    Vec<T> grad[3];
    double slip,derivative;
};

template<class T>
__global__ void initial(Space<T> s,Vec<T>* v) {
    int c=blockIdx.x,j=threadIdx.x;
    if(j>=nodes)return;
    int i=c*nodes+j;
    T a=j<s.mass[c].first()?T(0.):root(s.domain.groups[c].volume);
    v[i]=Vec<T>{sin(i*.731),sin(i*.97),cos(i*.171)}*a;
}

// Compare full three-dimensional quadrature with the analytic axial
// moments, including the product rule of the curved lift.
template<class T>
__global__ void inspect(Space<T> s,const Field<T>* field,Result<T>* result) {
    int c=blockIdx.x,k=threadIdx.x;
    auto& a=s.mass[c];
    auto& m=s.domain.mesh;
    auto& g=s.domain.groups[c];
    auto d=directions(a.chart,*s.frame);
    Result<T> y{};
    for(int j=0;j<g.count;j++) {
        auto& piece=m.cells[s.domain.member[g.first+j]];
        for(int h=0;h<piece.count;h++) {
            int id=piece.face[h];
            auto& face=m.faces[abs(id)-1];
            for(int u=0;u<face.tiles;u++) {
                auto q=face.samples[64*u+k];
                if(id<0) {
                    q.x=q.x-Vec<T>{face.shift.x,face.shift.y,face.shift.z};
                    q.normal=-q.normal;
                }
                auto sample=evaluate(field[c],a.chart.local(q.x),d,a.cubic);
                for(int l=0;l<3;l++)y.grad[l]=y.grad[l]-sample.u*(q.weight*q.normal[l]);
                if(face.boundary==Boundary::Lower || face.boundary==Boundary::Upper) {
                    for(int l=0;l<3;l++) {
                        y.slip=fmax(y.slip,fabs(value(sample.u[l])));
                        y.derivative=fmax(y.derivative,fabs(tangent(sample.u[l])));
                    }
                }
                if(value(q.normal[m.axis])<.5)continue;
                for(int l=0;l<8;l++) {
                    Gauss8 r(l);
                    auto x=q.x;
                    x[m.axis]=x[m.axis]-piece.height*r.point;
                    auto b=evaluate(field[c],a.chart.local(x),d,a.cubic);
                    auto w=q.weight*(piece.height*r.w);
                    y.volume=y.volume+w;
                    y.mean=y.mean+b.u*w;
                    y.energy=y.energy+w*dot(b.u,b.u);
                    for(int t=0;t<3;t++)y.grad[t]=y.grad[t]+b.grad.col[t]*w;
                }
            }
        }
    }
    result[c*64+k]=y;
}

template<class T>
void test(int n,int axis,T x,T y,std::vector<T> radii,bool rotating,RingBand band) {
    RingSpace<T> g(n,axis,x,y,radii,true,2,.2,rotating,false,band);
    auto s=g.s;
    int count=s.domain.count;
    gpu::DeviceArray<Vec<T>> v(count*nodes);
    gpu::DeviceArray<Field<T>> fields(count);
    gpu::DeviceArray<Result<T>> result(count*64);
    initial<<<count,32>>>(s,v.data());
    reconstruct(s,v.data(),fields.data());
    inspect<<<count,64>>>(s,fields.data(),result.data());
    auto stats=result.download();
    auto coeff=v.download();
    auto b=fields.download();
    auto groups=copy(s.domain.groups,count);
    double err=0.,de=0.,slip=0.,dslip=0.,ibp=0.,dg=0.,mean=0.,dm=0.,mass=0.;
    int walls=0;
    for(int c=0;c<count;c++) {
        Dual vol=groups[c].volume;
        if(groups[c].wall)walls++;
        double energy=0.,denergy=0.,volume=0.;
        double integral[3]{},deriv[3]{},grad[9]{},dt[9]{};
        for(int j=0;j<64;j++) {
            auto& a=stats[64*c+j];
            energy+=Dual(a.energy).v;denergy+=Dual(a.energy).d;
            volume+=Dual(a.volume).v;
            slip=std::max(slip,a.slip);dslip=std::max(dslip,a.derivative);
            for(int k=0;k<3;k++) {
                integral[k]+=Dual(a.mean[k]).v;deriv[k]+=Dual(a.mean[k]).d;
                for(int l=0;l<3;l++) {
                    grad[3*k+l]+=Dual(a.grad[k][l]).v;
                    dt[3*k+l]+=Dual(a.grad[k][l]).d;
                }
            }
        }
        double expected=0.,tangentEnergy=0.;
        for(int j=0;j<nodes;j++)for(int k=0;k<3;k++) {
            Dual u=coeff[c*nodes+j][k];
            expected+=u.v*u.v;tangentEnergy+=2.*u.v*u.d;
        }
        for(int j=0;j<3;j++) {
            Dual u=b[c].mean[j];
            mean=std::max(mean,std::abs(integral[j]/vol.v-u.v));
            dm=std::max(dm,std::abs((deriv[j]-vol.d*u.v)/vol.v-u.d));
        }
        for(int j=0;j<9;j++) {
            ibp=std::max(ibp,std::abs(grad[j]));
            dg=std::max(dg,std::abs(dt[j]));
        }
        mass=std::max(mass,std::abs(volume/vol.v-1.));
        err=std::max(err,std::abs(energy/expected-1.));
        de=std::max(de,std::abs((denergy-tangentEnergy)/expected));
    }
    std::cout<<"n="<<n<<" axis="<<axis<<" frame="<<rotating<<" cubic="<<(band==RingBand::TangentialCubic)
             <<" groups="<<count<<" wall="<<walls<<" mass="<<mass
             <<" energy="<<err<<" derivative="<<de<<" mean="<<mean<<" dmean="<<dm
             <<" ibp="<<ibp<<" dibp="<<dg<<" slip="<<slip<<" dslip="<<dslip<<'\n';
    require(walls>0 && mass<1.e-11 && err<1.e-10 && de<1.e-9,"annulus mass or tangent");
    require(mean<1.e-8 && dm<1.e-6 && ibp<1.e-8 && dg<1.e-6,"annulus mean or gradient");
    require(slip<1.e-8 && dslip<1.e-6,"annulus wall trace");
}
}
int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    for(auto band:{RingBand::Quadratic,RingBand::TangentialCubic})for(bool rotating:{false,true}) {
        test<double>(4,0,.5,.5,{.1871,.224,.261,.32,.361,.421},rotating,band);
        test<double>(8,1,.49,.503,{.1871,.224,.261,.32,.361,.421},rotating,band);
        test<Dual>(8,2,{.49,.12},{.503,-.07},
                   {{.1871,.04},{.224,-.02},{.261,.014},{.32,.009},{.361,.03},{.421,-.03}},rotating,band);
        if(argc>1)for(int n:{8,12,16,24})test<double>(n,2,.5,.5,{.181,.199,.212,.38,.401,.423},rotating,band);
    }
}
