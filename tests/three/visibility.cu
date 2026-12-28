#include "three/visibility.cuh"
#include "three/basis.cuh"
#include "facet_check.cuh"
#include <algorithm>
#include <array>
#include <vector>

using namespace arborflow::three;

namespace {
constexpr double h=1./64;
constexpr Point pivot{.5,.5,.5};

mesh::Geometry plates(double width) {
    mesh::Geometry wall;
    for(double y:{.5-.5*width,.5+.5*width}) {
        unsigned i=wall.positions.size();
        for(int v=0;v<4;v++) wall.positions.push_back({.3+.4*(v%2),y,.33+.34*(v/2)});
        wall.triangles.push_back({i,i+2,i+1});
        wall.triangles.push_back({i+1,i+2,i+3});
    }
    return wall;
}

// The gap contains real velocity nodes. Far probes on the two inward
// normals hit the opposite wall and could otherwise sample the far stream.
__global__ void verify(Grid g,const Boundary<double>* b,const WallSample<double>* tau,
                       const PressureTrace<double>* p,const Point* u,const Point* w,int* counts) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes || fabs(b[k].distance)>=h/2) return;
    auto x=g.cells[k/nodes].node(k%nodes);
    if(fabs(x.x-.5)>.1 || fabs(x.z-.5)>.08) return;
    if(fabs(x.y-.5)<h) {
        atomicAdd(counts,1);
        if(tau[k].valid || p[k].valid || p[k].pressure!=0 || dot(u[k]-w[k],u[k]-w[k])>1.e-28)
            atomicAdd(counts+2,1);
    } else {
        atomicAdd(counts+1,1);
        if(!tau[k].valid || !p[k].valid) atomicAdd(counts+2,1);
    }
}

void gapTest(bool narrow,bool band=false) {
    double width=narrow ? 3*h : .32;
    Options o;
    o.grid={8,4,3};
    o.membrane=o.membraneShift=true;
    o.wallBand=band;
    o.body.origin=pivot;
    o.body.speed=o.body.heave=o.body.spin=o.body.stretch=0;
    o.probeGap=5;
    o.background.x=.25;
    Flow flow(o,plates(width));
    flow.advance(2);
    auto report=flow.report();
    require(report.finite && !report.pressure.failures && report.fluxDivergence<1e-7,
            "nonfinite flow on a coplanar extension of an open edge");
    auto total=readIntegral(flow);
    require(total.valid==!narrow && total.coverage==double(!narrow),"wrong two-sided coverage");
    if(narrow) for(int a=0;a<3;a++)
        require(total.pressureForce[a]==0 && total.viscousForce[a]==0 && total.moment[a]==0,
                "partial load reported as valid");
    std::vector<PressureSite<double>> query;
    for(int side:{-1,1}) for(int sign:{-1,1})
        query.push_back({{.5,.5+side*width/2,.5},{0.,double(sign),0.},0.});
    gpu::DeviceArray<PressureSite<double>> sites;
    sites.upload(query);
    gpu::DeviceArray<PressureTrace<double>> result(query.size());
    flow.sampleWallPressure(sites.data(),int(query.size()),result.data());
    auto data=result.download();
    for(int j=0;j<4;j++) {
        bool valid=!narrow || j==0 || j==3;
        require(data[j].valid==valid && (valid || data[j].pressure==0),"site crossed a second sheet");
    }
    SurfaceSite material[]={{0,.5,.5,-1},{0,.5,.5,1},{2,.5,.5,-1},{2,.5,.5,1}};
    gpu::DeviceArray<SurfaceSite> addresses;
    addresses.upload(material,4);
    gpu::DeviceArray<SurfaceSample<double>> samples(4);
    flow.sampleSurface(addresses.data(),4,samples.data());
    auto list=samples.download();
    for(int j=0;j<4;j++) {
        require(list[j].valid==data[j].valid && list[j].shearValid==data[j].valid,
                "material probe looked through another sheet");
        if(!list[j].valid)
            require(list[j].pressure==0 && list[j].shear.x==0,"blocked material values");
    }
    if(!narrow) return;
    auto g=flow.grid();
    gpu::DeviceArray<WallSample<double>> shear(g.count*nodes);
    gpu::DeviceArray<PressureTrace<double>> p(g.count*nodes);
    gpu::DeviceArray<int> counts(3);
    counts.fillBytes(0);
    flow.wallShear(shear.data());
    flow.wallPressure(p.data());
    verify<<<blocks(g.count*nodes),threads>>>(g,flow.boundary(),shear.data(),p.data(),
                                             flow.projected(),flow.velocity(),counts.data());
    auto hits=counts.download();
    std::cout<<"blocked="<<hits[0]<<" exterior="<<hits[1]<<" wrong="<<hits[2]<<'\n';
    require(hits[0]>0 && hits[1]>0 && !hits[2],"incorrect near-wall probe masks");
}

void addBox(mesh::Geometry& wall,Point lo,Point hi) {
    unsigned base=wall.positions.size();
    for(int i=0;i<8;i++)wall.positions.push_back(
        {i&1?hi.x:lo.x,i&2?hi.y:lo.y,i&4?hi.z:lo.z});
    for(int a=0;a<3;a++)for(int s=0;s<2;s++) {
        unsigned i=base+(s<<a),j=1u<<tangential(a,0),k=1u<<tangential(a,1);
        if(s==(a==1))std::swap(j,k);
        wall.triangles.push_back({i,i+j,i+j+k});
        wall.triangles.push_back({i,i+j+k,i+k});
    }
}
// Start inside a slab. Some rays meet another slab after leaving,
// including hits at a shared diagonal or on a periodic image.
__global__ void compareExits(Visibility view,int n,int* checks) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double x=(int(i%257)-128)/1024.,z=(int(i/257%129)-64)/512.;
    double d=i%3==0 ? 1.e-10 : (i%3==1 ? .125*h : h);
    Point p{.5+x,.5-d,.5+z};
    if(i&1) p.y+=1.;
    Point ray{i%4 ? .4*x : 0.,1.,i%4 ? .7*z : 0.};
    ray=ray*(1./sqrt(dot(ray,ray)));
    double r=(.5+i/257/129)*h;
    int direct=visibleProbes<false>(view,p,ray,r,h,true);
    int fast=visibleProbes(view,p,ray,r,h,true);
    if(direct!=fast) atomicAdd(checks,1);
    atomicAdd(checks+1+direct,1);
}
void outward() {
    mesh::Geometry wall;
    addBox(wall,{.25,.4,.25},{.75,.5,.75});
    addBox(wall,{.5,.5+3*h,.375},{.7,.5+3.25*h,.625});
    surface::SurfaceData geometry;
    geometry.build(wall,{},true);
    gpu::DeviceArray<int> checks(5);
    checks.fillBytes(0);
    constexpr int n=257*129*5;
    compareExits<<<blocks(n),threads>>>({geometry.view()},n,checks.data());
    auto counts=checks.download();
    for(int j=1;j<=4;j++)require(counts[j]>0,"missing visible prefix");
    std::cout<<"outward queries="<<n<<" mismatches="<<counts[0]<<'\n';
    require(!counts[0],"incorrect early exit");
}

__global__ void rays(Visibility view,int* out) {
    int i=threadIdx.x;
    // Start on a sheet, aim at the other, exactly through its shared edge.
    // The sheet pair straddles the y-periodic seam in world coordinates.
    Point p{.5,.98,.5};
    out[i]=visibleProbes(view,p,{0,1,0},(.5+i)*h,h);
}
void periodic() {
    auto m=plates(3*h);
    for(auto& x:m.positions) x.y+=.98-(.5-1.5*h)-1.;
    surface::SurfaceData wall;
    wall.build(m,{},false);
    gpu::DeviceArray<int> found(4);
    rays<<<1,4>>>({wall.view()},found.data());
    auto a=found.download();
    require(a[0]==3 && a[1]==2 && a[2]==1 && a[3]==0,"periodic visible prefix");

    // All 27 GLL points look pure, but a very small facet is hidden
    // between them on a coarse leaf (or just past the periodic seam).
    mesh::Geometry patch;
    patch.positions={{.021,.035,.02},{.022,.035,.02},{.021,.035,.021}};
    patch.triangles={{0,1,2}};
    surface::SurfaceData obstacle;
    obstacle.build(patch,{},false);
    gpu::DeviceArray<Cell> cells;
    cells.upload(std::vector<Cell>{{{0,0,0},.125},{{.25,0,0},.125}});
    gpu::DeviceArray<Boundary<double>> band;
    std::vector<Boundary<double>> pure(2*nodes);
    for(auto& v:pure) v.distance=2*h;
    band.upload(pure);
    gpu::DeviceArray<double> support;
    support.upload(std::vector<double>{1,1});
    gpu::DeviceArray<unsigned char> counts(2*nodes);
    Grid g{};
    g.cells=cells.data();
    g.count=2;
    g.locations=2*nodes;
    checkVisibility(g,h,64,1,{obstacle.view()},band.data(),support.data(),counts.data());
    auto valid=support.download();
    require(valid[0]==0 && valid[1]==1,"hidden geometry in coarse polynomial support");
}
}

int main() try {
    periodic();
    outward();
    gapTest(true);
    gapTest(false);
#ifdef ARBORFLOW_CHECK_BAND
    gapTest(true,true);
#endif
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
