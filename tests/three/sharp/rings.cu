#include "ring_fixture.cuh"
#include "three/sharp/quadrature.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>

using namespace sharp_test;
using arborflow::Dual;
namespace {
struct Error {
    double area,first,moment,dArea,dFirst,dMoment;
    int missing;
};
__global__ void closure(Mesh<Dual> m,Error* error) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=m.count)return;
    auto& cell=m.cells[c];
    Tangent area{},first[3]{},mom{};
    int invalid=0;
    for(int j=0;j<cell.count;j++) {
        int id=cell.face[j];
        auto& f=m.faces[abs(id)-1];
        if((id<0?f.right:f.left)!=c || !f.samples || !f.tiles)invalid++;
        for(int i=0;i<f.tiles*TriangleRule::count;i++) {
            auto q=f.samples[i];
            auto dx=q.x-cell.centre;
            if(id<0)dx=dx-Tangent{f.shift.x,f.shift.y,f.shift.z};
            if(!(q.weight.v>0.) || fabs(dot(q.normal,q.normal).v-1.)>1.e-13)invalid++;
            auto w=q.normal*(q.weight*(id>0?1.:-1.));
            area=area+w;
            for(int l=0;l<3;l++) {
                first[l]=first[l]+w*dx[l];
                mom[l]=mom[l]+w[l]*dx[l]*dx[l];
            }
        }
    }
    Error out{};
    out.missing=invalid;
    for(int i=0;i<3;i++) {
        out.area=fmax(out.area,fabs(area[i].v));
        out.dArea=fmax(out.dArea,fabs(area[i].d));
        out.moment=fmax(out.moment,fabs(mom[i].v));
        out.dMoment=fmax(out.dMoment,fabs(mom[i].d));
        for(int j=0;j<3;j++) {
            auto diff=first[i][j]-cell.volume*double(i==j);
            out.first=fmax(out.first,fabs(diff.v));
            out.dFirst=fmax(out.dFirst,fabs(diff.d));
        }
    }
    error[c]=out;
}
void test(int n,int axis,double x,double y,bool contact=false) {
    std::vector<Dual> radii{{contact?.1875:.1871,.04},{.224,-.02},{.261,.014},{.32,.009},{.361,.03},{.421,-.03}};
    Annulus<Dual> grid(n,axis,{x,.12},{y,-.07},radii,true);
    auto m=grid.cut;
    auto rs=grid.rings;
    std::cout<<"n="<<n<<" axis="<<axis<<" pieces="<<m.count<<" faces="<<m.faceCount
             <<" sites="<<grid.mesh.pointCount()<<" contact="<<m.contact;
    gpu::DeviceArray<Error> error(m.count);
    closure<<<blocks(m.count),threads>>>(m,error.data());
    double gap=0.,derivative=0.;
    for(auto e:error.download()) {
        require(!e.missing,"invalid quadrature sites");
        gap=std::max({gap,e.area,e.first,e.moment});
        derivative=std::max({derivative,e.dArea,e.dFirst,e.dMoment});
    }
    std::cout<<" closure="<<gap<<" dclosure="<<derivative;
    auto cells=copy(m.cells,m.count);
    auto faces=copy(m.faces,m.faceCount);
    std::vector<int> references(m.faceCount);
    double integral=0.,tangentError=0.;
    for(int layer=0;layer<rs.layers;layer++) {
        double vol=0.,dv=0.,wall=0.,dwall=0.;
        double first[3]{},gradient[3]{};
        for(auto& c:cells)if(c.layer==layer) {
            auto v=c.volume;
            vol+=v.v;dv+=v.d;
            for(int j=0;j<3;j++) {
                first[j]+=c.centre[j].v*v.v;
                gradient[j]+=c.centre[j].v*v.d+c.centre[j].d*v.v;
            }
            for(int k=0;k<c.count;k++)references[abs(c.face[k])-1]++;
        }
        auto lo=radii[layer],hi=radii[layer+1];
        double target=pi*(hi.v*hi.v-lo.v*lo.v);
        double dt=2.*pi*(hi.v*hi.d-lo.v*lo.d);
        integral=std::max(integral,std::abs(vol-target));
        tangentError=std::max(tangentError,std::abs(dv-dt));
        for(int j=0;j<3;j++) {
            auto z=axis==j?Dual(.5):rs.centre[j];
            integral=std::max(integral,std::abs(first[j]-z.v*target));
            tangentError=std::max(tangentError,std::abs(gradient[j]-z.d*target-z.v*dt));
        }
        if(!layer || layer==rs.layers-1) {
            for(auto& f:faces)if(f.boundary==(!layer?Boundary::Lower:Boundary::Upper)) {
                wall+=f.area.v;dwall+=f.area.d;
            }
            auto r=layer?hi:lo;
            integral=std::max(integral,std::abs(wall-2*pi*r.v));
            tangentError=std::max(tangentError,std::abs(dwall-2*pi*r.d));
        }
    }
    for(int i=0;i<m.faceCount;i++)require(references[i]==(faces[i].boundary==Boundary::Interior?2:1),
                                            "missing or duplicate face");
    std::cout<<" global="<<integral<<" dglobal="<<tangentError<<'\n';
    require(gap<2.e-11 && integral<2.e-11,"annular geometry");
    require(m.contact==contact,"annular contact");
    if(!m.contact)require(tangentError<1.e-8 && derivative<1.e-8,"annular shape derivative");
    if(axis==2 && !contact) {
        auto solve=[&](double t) {
            std::vector<double> r;
            for(auto a:radii)r.push_back(a.v+t*a.d);
            Annulus<double> perturbed(n,axis,x+.12*t,y-.07*t,r,true);
            auto g=perturbed.cut;
            require(m.count==g.count && m.faceCount==g.faceCount && !g.contact,"change in cut topology");
            return copy(g.cells,g.count);
        };
        for(double h:{1.e-5,2.e-6}) {
            auto before=solve(-h),after=solve(h);
            double e=0.,a=0.;
            for(std::size_t i=0;i<cells.size();i++) {
                auto& cell=cells[i];
                require(before[i].leaf==cell.leaf && after[i].leaf==cell.leaf &&
                        before[i].layer==cell.layer && after[i].layer==cell.layer,"changed ring fragment");
                for(int j=0;j<3;j++) {
                    double fd=(after[i].volume*after[i].centre[j]-before[i].volume*before[i].centre[j])/(2*h);
                    double analytic=cell.volume.d*cell.centre[j].v+cell.volume.v*cell.centre[j].d;
                    e+=std::pow(fd-analytic,2);a+=fd*fd;
                }
            }
            std::cout<<"n="<<n<<" h="<<h<<" centroid_moment_derivative="<<sqrt(e/a)<<'\n';
            require(e<1.e-12*a,"annulus first moment derivative");
        }
    }
}
void bench() {
    Annulus<double> g(32,2,.5,.5,{.181,.199,.212,.38,.401,.423},true,4);
    auto tree=g.tree.deviceView();
    auto table=g.patches.build(tree);
    std::cout<<"leaves="<<tree.count<<" pieces="<<g.cut.count<<" sample_bytes="
             <<g.mesh.pointCount()*sizeof(SurfacePoint<double>)<<" geometry_ms";
    for(int i=0;i<7;i++) {
        auto t=std::chrono::steady_clock::now();
        g.mesh.build(tree,table,g.rings);
        gpu::check(cudaDeviceSynchronize(),"ring timing");
        std::cout<<" "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
    }
    std::cout<<'\n';
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(9);
    for(int i=0;i<3;i++) {
        test(4,i,.5,.5);
        test(8,i,.49,.503);
    }
    test(8,2,.5,.5,true);
    bool disconnected=false;
    try {Annulus<double> g(3,2,.5,.5,{.2,.26,.34,.41},false);}
    catch(const std::runtime_error& e){disconnected=std::string(e.what()).find("disconnected")!=std::string::npos;}
    require(disconnected,"disconnected annular cell was accepted");
    if(argc>1)bench();
}
