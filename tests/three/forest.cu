#include "three/forest.cuh"
#include <diffibm/three/solver.cuh>
#include "three/transfer.cuh"
#include "three/mixed.cuh"
#include "check.hpp"
#include <algorithm>
#include <array>
#include <iomanip>
#include <random>

using namespace diffibm;
using namespace diffibm::three;

namespace {
struct Layout {
    std::vector<three::Cell> cells;
    std::vector<Face> faces;
    std::vector<std::uint8_t> levels;
    template<class T> static std::vector<T> read(const T* p, size_t count) {
        std::vector<T> v(count);
        gpu::check(cudaMemcpy(v.data(),p,sizeof(T)*count,cudaMemcpyDeviceToHost),"audit octree");
        return v;
    }
    explicit Layout(Grid g) : cells(read(g.cells,g.count)),faces(read(g.faces,6*g.count)),
                              levels(read(g.levels,g.count)) {}
    void verify() const {
        int split=0, fine=0;
        double volume=0;
        for(int c=0;c<int(cells.size());c++) {
            const auto& a=cells[c];
            volume+=a.h*a.h*a.h;
            for(int f=0;f<6;f++) {
                auto face=faces[6*c+f];
                int axis=f/2;
                split+=face.count()==4;
                fine+=face.piece>=0 && face.piece<4;
                for(int q=0;q<face.count();q++) {
                    int j=face.neighbor[q];
                    const auto& b=cells.at(j);
                    auto back=faces[6*j+(f^1)];
                    int sub=face.count()==4 ? q : face.piece;
                    if(face.count()==4) require(back.piece==q && b.h*2==a.h,"wrong subface");
                    require(back.neighbor[back.count()==4 ? sub : 0]==c,"face reciprocity");
                    double z=a.lo[axis]+(f%2)*a.h-b.lo[axis]-(1-f%2)*b.h;
                    closeTo(z-round(z),0,1e-13,"face plane");
                    for(int d=0;d<2;d++) {
                        int t=tangential(axis,d);
                        int half=sub<0 ? 0 : (sub>>d)&1;
                        closeTo(b.lo[t]-a.lo[t],half*(a.h-b.h),1e-13,"face quadrant");
                    }
                }
            }
        }
        require(split>0 && fine==4*split,"missing 2:1 interfaces");
        closeTo(volume,1,1e-11,"octree volume");
        std::cout<<" leaves="<<cells.size()<<" coarse_faces="<<split
                 <<" levels="<<int(*std::min_element(levels.begin(),levels.end()))
                 <<".."<<int(*std::max_element(levels.begin(),levels.end()))<<'\n';
    }
};

Tangent polynomial(Point x) {
    double a=x.x,b=x.y,c=x.z;
    return {{a*a*b*c-2*b*c+0.5,c*c*b*b},{1,a*b*c},{b*b+c*c+a*a,2*c*a*a-b}};
}
std::array<double,6> integral(const Layout& m, const std::vector<Tangent>& field) {
    std::array<double,6> sum{};
    for(int c=0;c<int(m.cells.size());c++) for(int j=0;j<27;j++) {
        double h=m.cells[c].h, w=h*h*h*mass(j);
        for(int d=0;d<3;d++) {
            sum[d]+=field[27*c+j][d].v*w;
            sum[3+d]+=field[27*c+j][d].d*w;
        }
    }
    return sum;
}
double modal(const three::Cell& c,int i,int slot) {
    // Product of three affine functions, exact under arbitrary level jumps.
    double v=(slot-3.5)/4;
    for(int a=0;a<3;a++)
        v*=(i&(1<<a)) ? (a+1)*c.h/(2*rt3) : 1+(a+1)*(c.lo[a]+.5*c.h);
    return v;
}
void checkPressure(Grid old,Grid next,const Layout& a,const Layout& b,const Sources* map) {
    gpu::DeviceArray<Pressure> src,dst(8*next.count);
    std::vector<Pressure> original(8*old.count);
    for(int j=0;j<8;j++) for(int c=0;c<old.count;c++)
        for(int i=0;i<8;i++) original[j*old.count+c].v[i]=modal(a.cells[c],i,j);
    src.upload(original);
    double worst=0;
    for(int latest=0;latest<4;latest++) {
        dst.fillBytes(0);
        transferHistory(old,next,map,src.data()+latest*old.count,dst.data());
        auto projected=dst.download();
        for(int j=0;j<8;j++) for(int c=0;c<next.count;c++) for(int i=0;i<8;i++) {
            double target=j%4==0 ? modal(b.cells[c],i,j+latest) : 0.;
            double v=projected[j*next.count+c].v[i];
            closeTo(v,target,1e-11,"modal Q1 transfer");
            worst=std::max(worst,std::abs(v-target));
        }
    }
    std::cout<<"pressure remap max="<<worst<<'\n';
}
void checkTransfer(Grid old, Grid next) {
    Layout a(old), b(next);
    gpu::DeviceArray<Sources> map(next.count);
    mapSources(old,next,map.data());
    checkPressure(old,next,a,b,map.data());
    int split=0,merged=0,kept=0,depth=0;
    auto ranges=map.download();
    for(int i=0;i<next.count;i++) {
        int delta=b.levels[i]-a.levels.at(ranges[i].begin);
        kept+=delta==0;
        merged+=delta<0;
        split+=delta>0;
        depth=std::max(depth,std::abs(delta));
    }
    require(split>0 && merged>0 && kept>0,"not a dynamic transition");
    std::mt19937 rng(731);
    std::uniform_real_distribution<double> random(-1,1);
    gpu::DeviceArray<Tangent> src,dst(27*next.count);
    double worst=0;
    for(int trial=0;trial<2;trial++) {
        std::vector<Tangent> data(27*old.count);
        for(int k=0;k<27*old.count;k++) {
            data[k]=polynomial(a.cells[k/27].node(k%27));
            if(trial) for(int d=0;d<3;d++) data[k][d]={random(rng),random(rng)};
        }
        src.upload(data);
        transfer(old,next,map.data(),src.data(),dst.data());
        auto result=dst.download();
        auto before=integral(a,data), after=integral(b,result);
        for(int d=0;d<6;d++) closeTo(after[d],before[d],1e-11,"DG remap integral");
        if(!trial) for(int k=0;k<27*next.count;k++) {
            auto expected=polynomial(b.cells[k/27].node(k%27));
            for(int d=0;d<3;d++) {
                double dv=std::abs(expected[d].v-result[k][d].v), dd=std::abs(expected[d].d-result[k][d].d);
                require(dv<1e-11 && dd<1e-11,"pointwise remap");
                worst=std::max({worst,dv,dd});
            }
        }
    }
    std::cout<<" kept="<<kept<<" refined="<<split<<" merged="<<merged<<" max_level_change="<<depth
             <<" polynomial_max="<<worst<<'\n';
}

mesh::Geometry tetrahedron() {
    mesh::Geometry b;
    b.positions={{.35,.46,.48},{.45,.46,.48},{.4,.59,.48},{.4,.5,.58}};
    b.triangles={{0,2,1},{0,1,3},{0,3,2},{1,2,3}};
    return b;
}
}
int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    Forest octreeGrid({6,4,2});
    gpu::DeviceArray<int> step(1);
    gpu::DeviceArray<Frame> frame(1);
    Topology old,next;
    Body moving;
    moving.origin={0.048,0.37,0.52};
    moving.speed=0.51;
    moving.stretch=0.22;
    auto update=[&](int k,Topology& out) {
        step.upload(&k,1);
        setFrame(moving,step.data(),.25,frame.data());
        octreeGrid.update(frame.data());
        out.assign(octreeGrid.mesh());
        require(out.same(octreeGrid.leaves()),"layout changed during import");
        Layout(out.view()).verify();
    };
    update(0,old);
    update(3,next);
    checkTransfer(old.view(),next.view());
    checkTransfer(next.view(),old.view());

    // Exact tangencies at 3/8 and 1/2 triggered additional splits on
    // repeat calls at non-power-of-two resolutions.
    step.fillBytes(0);
    setFrame({},step.data(),1.,frame.data());
    for(int n:{12,24,48}) {
        Forest repeated({n,2,2});
        repeated.update(frame.data());
        old.assign(repeated.mesh());
        repeated.update(frame.data());
        require(old.same(repeated.leaves()),"identical frame changed the octree");
        std::cout<<"repeat roots="<<n<<" leaves="<<old.view().count<<'\n';
    }

    // Consume the upstream public motion API itself and verify that a
    // second call, which invalidates the borrowed view, preserves our copy.
    octree::MotionGrid3D cfg{{{0,0,0},{1,1,1}}, {.125,.125,.125},{.01,.01,.01},
                              3,{{.2,.25,.25},{.85,.75,.75}},1};
    octree::AdaptiveMotion3D motion(cfg,tetrahedron());
    motion.updateDevice({});
    old.assign(motion.deviceMesh());
    three::Options o;
    o.immersed=false;
    o.background={.25,-.125,.375};
    three::Flow flow(o,motion.deviceMesh());
    double energy=flow.report().energy.v;
    int rejected=0;
    for(int i=0;i<3;i++) {
        auto invalid=motion.deviceMesh();
        if(i==0) invalid.neighbors=nullptr;
        if(i==1) invalid.view.tree.codes=nullptr;
        if(i==2) invalid.view.nearCount=1;
        try { flow.regrid(invalid); }
        catch(const std::invalid_argument&) { rejected++; }
    }
    require(rejected==3,"invalid same-size frame reached the fast path");
    auto shallow=o;
    shallow.grid.level=2;
    try { three::Flow undersampled(shallow,motion.deviceMesh()); }
    catch(const std::invalid_argument&) { rejected++; }
    require(rejected==4,"under-resolved external probe lattice");
    auto initial=Layout(old.view());
    initial.verify();
    octree::Pose3D pose{{.4,.5,.5},{0,1,0},0.45,{.3,0,0}};
    motion.updateDevice(pose);
    next.assign(motion.deviceMesh());
    flow.regrid(motion.deviceMesh());
    flow.regrid(motion.deviceMesh());
    flow.advance(2);
    auto result=flow.report();
    require(result.finite && !result.pressure.failures && result.changes==1 &&
            result.leaves==next.view().count,"external solver regrid or duplicate frame");
    closeTo(result.energy.v,energy,1e-11,"external free stream");
    Layout(next.view()).verify();
    require(!old.same(motion.deviceView()),"motion should change octree");
    checkTransfer(old.view(),next.view());
}
