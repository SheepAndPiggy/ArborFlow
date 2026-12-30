#include "plate_fixture.cuh"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#ifdef ARBORFLOW_CUT_POLYGON
#include <CutFaces3D.hpp>
#endif

using namespace sharp_test;
namespace {
struct Moments {
    double area=0.;
    Point moment{};
};

#ifdef ARBORFLOW_CUT_POLYGON
// Reconstruct the clipped points from material barycentric weights.
// A coplanar triangle has two closed contacts but only one area owner.
__global__ void triangles(octree::OcTreeDeviceView tree,mesh3d::CutFaceView3D rows,
                          surface::TriangleView3D surface,Moments* sums,int* error) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(unsigned(i)>=tree.count)return;
    Moments m{};
    for(auto j=rows.offsets[i];j<rows.offsets[i+1];j++) {
        auto& row=rows.faces[j];
        mesh3d::CutPolygon3D p;
        row.polygon(tree,surface,p);
        if(p.count<0 || p.inputId!=surface.inputIds[row.triangle] || p.bodyId!=0)atomicOr(error,1);
        if(p.count<3 || !p.ownsArea)continue;
        auto& tri=surface.bvh.triangles[row.triangle];
        Point a{},b{};
        for(int k=0;k<p.count;k++) {
            Point x{};
            auto& v=p.vertices[k];
            for(int d=0;d<3;d++) {
                for(int r=0;r<3;r++)x[d]+=v.barycentric[r]*tri.v[r][d];
                if(fabs(v.xyz[d]-x[d])>1.e-12)atomicOr(error,2);
            }
            if(!k)a=x;
            if(k>=2) {
                auto z=cross(b-a,x-a);
                double w=.5*sqrt(dot(z,z));
                m.area+=w;
                m.moment=m.moment+(a+b+x)*(w/3.);
            }
            b=x;
        }
    }
    sums[i]=m;
}
#endif

template<class T>
void run(int n,int axis,double angle,double offset,double length,bool contact=false,bool skew=false) {
    PlateGrid<T> g(n,axis,angle,offset,length,1,.029,0.,skew);
    auto tree=g.tree.deviceView();
    auto m=g.fluid;
    auto pieces=copy(m.cells,m.count);
    auto faces=copy(m.faces,m.faceCount);
    auto first=copy(m.leafStart,tree.count+1);
    require(first.front()==0 && first.back()==m.count,"plate leaf prefix");
    std::vector<int> left(m.faceCount),right(m.faceCount);
    double closure=0.,dclosure=0.,total=0.,dtotal=0.,area[2]{},da[2]{},through=0.;
    int split=0,opening=0,paired=0;
    for(unsigned leaf=0;leaf<tree.count;leaf++) {
        require(first[leaf]<first[leaf+1],"missing plate leaf");
        for(int i=first[leaf];i<first[leaf+1];i++) {
            auto& a=pieces[i];
            require(a.leaf==int(leaf) && a.count>=4 && Dual(a.volume).v>0.,"invalid fluid piece");
            double x[3]{},dx[3]{},volume=0.,dv=0.;
            for(int k=0;k<a.count;k++) {
                int id=a.face[k],j=std::abs(id)-1,sign=id<0?-1:1;
                auto& f=faces.at(j);
                require((id<0?f.right:f.left)==i,"wrong oriented incidence");
                ++(id<0?right:left)[j];
                Dual ar=f.area;
                for(int d=0;d<3;d++) {
                    Dual n=f.normal[d],u=f.centre[d],b=a.centre[d];
                    double A=sign*ar.v*n.v,D=sign*(ar.v*n.d+ar.d*n.v);
                    x[d]+=A;dx[d]+=D;
                    double v=u.v-(id<0?f.shift[d]:0.)-b.v;
                    volume+=A*v/3.;dv+=(D*v+A*(u.d-b.d))/3.;
                }
            }
            for(int d=0;d<3;d++) {
                closure=std::max(closure,std::abs(x[d]));
                dclosure=std::max(dclosure,std::abs(dx[d]));
            }
            closeTo(volume,Dual(a.volume).v,1.e-13,"translated piece volume");
            if(!m.contact)closeTo(dv,Dual(a.volume).d,1.e-12,"volume derivative");
            total+=volume;dtotal+=dv;
            split+=int(a.strip==1);
        }
    }
    std::vector<Moments> areaByLeaf(tree.count);
    for(int i=0;i<m.faceCount;i++) {
        auto& f=faces[i];
        require(left[i]==int(f.left>=0) && right[i]==int(f.right>=0),"unpaired facet");
        if(f.boundary==Boundary::Interior) {
            auto& a=pieces.at(f.left);
            auto& b=pieces.at(f.right);
            if(std::min(a.layer,b.layer)==2 && std::max(a.layer,b.layer)==3) {
                require(a.strip==b.strip && a.strip!=1,"pressure connection through solid");
                through+=Dual(f.area).v;opening++;
            }
        }
        if(f.boundary!=Boundary::Lower && f.boundary!=Boundary::Upper)continue;
        int k=f.boundary==Boundary::Upper;
        area[k]+=Dual(f.area).v;da[k]+=Dual(f.area).d;
        int part=f.left<0?f.right:f.left;
        require(pieces[part].strip==1 && pieces[part].layer==(k?2:3),"wrong side of plate");
        if(f.left<0)continue;
        const auto& other=faces.at(i+1);
        require(f.right<0 && other.left<0 && other.right>=0 &&
                other.boundary!=f.boundary && Dual(f.area).v==Dual(other.area).v,"missing opposite face");
        int owner=pieces[f.left].leaf;
        if(pieces[other.right].leaf!=owner)
            for(int d=0;d<3;d++)if(Dual(f.normal[d]).v>0.)owner=pieces[other.right].leaf;
        auto& t=areaByLeaf[owner];
        t.area+=Dual(f.area).v;
        for(int d=0;d<3;d++)t.moment[d]+=Dual(f.centre[d]).v*Dual(f.area).v;
        paired++;
    }
    double geometry=0.;
#ifdef ARBORFLOW_CUT_POLYGON
    surface::SurfaceData shape(g.surface);
    surface::TriangleView3D view{shape.view(),shape.sortedTriangleIds().data()};
    mesh3d::CutFaces3D table;
    auto rows=table.build(tree,view);
    gpu::DeviceArray<Moments> sums(tree.count);
    gpu::DeviceArray<int> error(1);error.fillBytes(0);
    triangles<<<blocks(tree.count),threads>>>(tree,rows,view,sums.data(),error.data());
    auto expected=sums.download();
    require(!error.download()[0],"material polygon");
    for(unsigned i=0;i<tree.count;i++) {
        geometry=std::max(geometry,std::abs(expected[i].area-areaByLeaf[i].area));
        for(int d=0;d<3;d++)
            geometry=std::max(geometry,std::abs(expected[i].moment[d]-areaByLeaf[i].moment[d]));
    }
    std::cout<<"triangles="<<rows.count<<" polygon_error="<<geometry<<" ";
#endif
    std::cout<<"axis="<<axis<<" angle="<<angle<<" skew="<<skew<<" leaves="<<tree.count<<" cells="<<m.count
             <<" mesh_contact="<<m.contact<<" wall="<<paired<<" openings="<<opening
             <<" area="<<area[0]<<" da="<<da[0]<<" closure="<<closure<<" dclosure="<<dclosure
             <<" volume="<<total<<" dvolume="<<dtotal<<'\n';
    require(geometry<1.e-12 && closure<1.e-12 && split && paired && opening && through>0.,"plate coverage");
    closeTo(total,1.,1.e-11,"volume of both sides");
    if(contact)require(m.contact,"unreported contact");
    if constexpr(std::is_same_v<T,Dual>) {
        require(!m.contact && dclosure<1.e-11,"unexpected contact or tangent imbalance");
        closeTo(dtotal,0.,1.e-11,"volume tangent");
    }
    for(int j=0;j<2;j++) {
        closeTo(area[j],length*g.span,1.e-12,"plate side area");
        if constexpr(std::is_same_v<T,Dual>)closeTo(da[j],.063*g.span,1.e-11,"area tangent");
    }

    auto rejected=[&](Plate<T> p) {
        bool bad=false;
        PlateMesh<T> attempt;
        try {attempt.build(tree,g.patches.build(tree),g.layers,p);}
        catch(const std::invalid_argument&){bad=true;}
        require(bad,"invalid plate accepted");
    };
    auto p=g.plate;
    std::swap(p.begin,p.end);rejected(p);
    p=g.plate;p.begin=-3.;p.end=3.;rejected(p);
    p=g.plate;p.tangent=g.layers.normal;rejected(p);
}

void timing(int n) {
    PlateGrid<double> g(n,2,.371,.0137,.467,1,.16/n,0.,true);
    auto tree=g.tree.deviceView();
    auto patches=g.patches.build(tree);
    SlabMesh<double> base;
    base.build(tree,patches,g.layers);
    gpu::check(cudaDeviceSynchronize(),"warm up plane geometry");
    using Clock=std::chrono::steady_clock;
    for(int i=0;i<5;i++) {
        auto begin=Clock::now();
        auto infinite=base.build(tree,patches,g.layers);
        gpu::check(cudaDeviceSynchronize(),"assemble layers");
        auto mid=Clock::now();
        auto finite=g.geometry.build(tree,patches,g.layers,g.plate);
        gpu::check(cudaDeviceSynchronize(),"assemble plate");
        auto end=Clock::now();
        std::cout<<"roots="<<n<<" leaves="<<tree.count<<" layers="<<infinite.count
                 <<" finite="<<finite.count<<" faces="<<finite.faceCount
                 <<" slab_ms="<<std::chrono::duration<double,std::milli>(mid-begin).count()
                 <<" plate_ms="<<std::chrono::duration<double,std::milli>(end-mid).count()<<'\n';
    }
}
}

int main(int argc,char**) {
    std::cout<<std::unitbuf<<std::setprecision(10);
    for(int d:{2,0,1}) {
        run<double>(4,d,0.,0.,.5,true);
        run<Dual>(5,d,.371,.0137,.467);
        run<Dual>(5,d,.371,.0137,.467,false,true);
        run<double>(4,d,-.492,-.072,.107);
    }
    if(argc>1)for(int n:{8,16,32,64})timing(n);
}
