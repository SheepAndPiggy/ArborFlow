#include "three/forest.cuh"
#include "three/schur.cuh"
#include "check.hpp"
#include <bit>
#include <set>
#include <random>
#include <iomanip>
#include <algorithm>
using namespace arborflow::three;
namespace {
__global__ void adjoint(Grid grid,const Point* u,Pressure* b) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<grid.count) b[c]=divergence(grid,u,c);
}
// The piecewise RT1 normal on a coarse face must match the sum of four
// subfaces when tested against each of the coarse tangential Q1 modes.
__global__ void fluxAudit(Grid grid,const Point* flux,const Pressure* b,double* errors) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=grid.count) return;
    double jump=0,commute=0;
    for(int f=0;f<6;f++) {
        auto adj=grid.face(c,f);
        auto self=plane(flux,c,f/2,2*(f%2));
        if(adj.piece>=0 && adj.piece<4) continue;
        Trace<double> other{};
        for(int j=0;j<adj.count();j++) {
            auto m=plane(flux,adj.neighbor[j],f/2,2-2*(f%2));
            if(adj.count()==1) other=m;
            else other.add(childTranspose(m,j),0.25);
        }
        for(int t=0;t<4;t++) jump=fmax(jump,fabs(self.v[t]-other.v[t]));
    }
    for(int k=0;k<27;k++) {
        double d=0,q=0, h=grid.cells[c].h;
        for(int a=0;a<3;a++) {
            int i=coordinate(k,a);
            for(int j=0;j<3;j++)
                d+=deriv(i,j)*flux[27*c+k+(j-i)*stride(a)][a];
        }
        for(int m=0;m<8;m++) {
            double basis=1;
            for(int a=0;a<3;a++) if(m&(1<<a)) basis*=rt3*(coordinate(k,a)-1);
            q+=b[c].v[m]*basis;
        }
        commute=fmax(commute,fabs(d+q/(h*h)));
    }
    errors[2*c]=jump;
    errors[2*c+1]=commute;
}
}
int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    Forest forest({6,3,1});
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    gpu::DeviceArray<Frame> frame(1);
    setFrame({},step.data(),1,frame.data());
    forest.update(frame.data());
    Topology mesh;
    mesh.assign(forest.mesh());
    auto g=mesh.view();
    int n=g.count;
    std::vector<Pressure> p(n);
    std::vector<Point> u(n*27);
    std::vector<double> w(n*27);
    std::mt19937 rng(980);
    auto random=[&]() { return std::uniform_real_distribution<double>(-1.,1.)(rng); };
    for(auto& m:p) for(double& v:m.v) v=random();
    for(auto& v:u) v={random(),random(),random()};
    for(auto& a:w) a=std::pow(10.,2*(random()-1));
    gpu::DeviceArray<Pressure> b(n),dp,rhs(n);
    gpu::DeviceArray<Point> du,grad(n*27),flux(n*27);
    gpu::DeviceArray<double> dw,errors(n*2);
    du.upload(u);
    dp.upload(p);
    dw.upload(w);
    applyMixed(g,dp.data(),dw.data(),grad.data(),b.data());
    adjoint<<<blocks(n),threads>>>(g,du.data(),rhs.data());
    reconstructFlux(g,du.data(),flux.data());
    fluxAudit<<<blocks(n),threads>>>(g,flux.data(),rhs.data(),errors.data());
    auto size=std::vector<arborflow::three::Cell>(n);
    gpu::check(cudaMemcpy(size.data(),g.cells,n*sizeof(Cell),cudaMemcpyDeviceToHost),"download test cells");
    auto weighted=grad.download();
    auto ap=b.download(),bu=rhs.download();
    double jump=0,commute=0;
    auto audit=errors.download();
    long double left=0,right=0,energy=0,expected=0,zero=0;
    for(int c=0;c<n;c++) {
        jump=std::max(jump,audit[2*c]);
        commute=std::max(commute,audit[2*c+1]);
        for(int m=0;m<8;m++) {
            left+=p[c].v[m]*bu[c].v[m];
            energy+=p[c].v[m]*ap[c].v[m];
        }
        zero+=bu[c].v[0];
        double h=size[c].h;
        for(int j=0;j<27;j++) for(int a=0;a<3;a++) {
            int k=27*c+j;
            double v=weighted[k][a]/w[k];
            right+=mass(j)*h*h*h*v*u[k][a];
            expected+=mass(j)*h*h*h*v*weighted[k][a];
        }
    }
    std::cout<<"cells="<<n<<" adjoint="<<double(left-right)<<" energy="<<double(energy)
             <<" relative="<<double(energy/expected-1)<<" flux_jump="<<jump<<" commute="<<commute<<'\n';
    closeTo(left-right,0,1e-11,"G B mass adjoint");
    closeTo(zero,0,1e-11,"global mass conservation");
    closeTo(energy/expected,1,1e-12,"pressure energy");
    require(energy>0 && jump<1e-12 && commute<1e-11,"RT1 consistency");
    Schur matrix;
    matrix.prepare(g,dw.data());
    matrix.multiply(dp.data(),b.data());
    auto assembled=b.download();
    auto layout=std::vector<Stencil>(n);
    gpu::check(cudaMemcpy(layout.data(),matrix.view().layout,n*sizeof(Stencil),cudaMemcpyDeviceToHost),"audit blocks");
    std::vector<Block> diag;
    auto readBlocks=[&] {
        auto bytes=matrix.matrixBytes()-n*sizeof(Stencil);
        require(bytes%sizeof(Block)==0,"invalid block layout");
        diag.resize(bytes/sizeof(Block));
        if(bytes) gpu::check(cudaMemcpy(diag.data(),matrix.view().data,bytes,cudaMemcpyDeviceToHost),"audit blocks");
    };
    readBlocks();
    matrix.precondition(dp.data(),b.data());
    auto z=b.download();
    double worst=0, invError=0;
    for(int c=0;c<n;c++) for(int i=0;i<8;i++) {
        double d=0;
        for(int j=0;j<8;j++) d+=diag.at(layout[c].first).col[j][i]*z[c].v[j];
        closeTo(d,p[c].v[i],1e-10,"pressure block inverse");
        invError=std::max(invError,std::abs(d-p[c].v[i]));
        closeTo(ap[c].v[i],assembled[c].v[i],1e-11,"assembled Schur action");
        worst=std::max(worst,std::abs(ap[c].v[i]-assembled[c].v[i]));
    }
    std::cout<<"Schur_max="<<worst<<" inverse_max="<<invError<<'\n';
    std::vector<Face> faces(6*n);
    gpu::check(cudaMemcpy(faces.data(),g.faces,faces.size()*sizeof(Face),cudaMemcpyDeviceToHost),
               "read pressure neighbours");
    for(int pass=0;pass<12;pass++) {
        for(int k=0;k<27*n;k++) {
            w[k]=1.;
            if(pass==1 && k/27<100) w[k]=.5;
            if(pass==2 && k%137==0) w[k]=.01+(.96*std::abs(random()));
            if(pass==3) w[k]=minimumMobility;
            // Every matching face is constant, yet the whole diagonal
            // cannot use the pure-phase formula. Test both contrasts.
            if(pass==4) w[k]=k%27==13 ? minimumMobility : 1.;
            if(pass==5) w[k]=k%27==13 ? 1. : minimumMobility;
            // A 6-root level-3 octree has 48 half-steps per direction.
            // Each of the two opposing planes is constant, but their
            // values differ. Across the periodic seam even the two
            // traces of the same plane have different mobilities.
            if(pass>=6 && pass<=8) {
                auto x=size[k/27].node(k%27);
                w[k]=.25+std::lround(48.*x[pass-6])/128.;
            }
            if(pass==9) w[k]=1.e-10;
            // Vary in all directions. Coincident traces match bitwise,
            // including the periodic seam. Perturb selected face centres
            // by one ulp in the second pass to force mixed row storage.
            if(pass>=10) {
                auto x=size[k/27].node(k%27);
                int key=0;
                for(int a=0;a<3;a++) key+=(a+1)*(std::lround(48*x[a])%48);
                w[k]=.125+key/512.;
                if(pass==11 && (k/27)%2 && k%27==14)
                    w[k]=std::nextafter(w[k],1.);
            }
        }
        dw.upload(w);
        matrix.prepare(g,dw.data());
        gpu::check(cudaMemcpy(layout.data(),matrix.view().layout,n*sizeof(Stencil),cudaMemcpyDeviceToHost),
                   "read shared pressure rows");
        std::set<int> active;
        int dense=0,opposing=0,packed=0,unequal=0;
        for(int c=0;c<n;c++) {
            auto& l=layout[c];
            require(l.first>=-1,"unresolved row owner");
            for(int f=0;f<6;f++) {
                auto a=faces[6*c+f];
                int j=l.next[f];
                if(a.piece==4) require(j==-1,"coarse pressure row");
                else if(j>=0) {
                    require(a.piece<0 && j==a.neighbor[0],"constant pressure face");
                    auto scale=size[c].h*w[27*c+node(f/2,2*(f%2),0,0)];
                    closeTo(l.scale[f%2],scale,0,"shared pressure scale");
                } else require(j==-2-a.neighbor[0],"dense pressure block neighbour");
                if(pass>=10 && a.piece<0) {
                    bool match=true;
                    for(int t=0;t<9;t++) {
                        int k=node(f/2,2*(f%2),t%3,t/3);
                        int l=node(f/2,2-2*(f%2),t%3,t/3);
                        match &= w[27*c+k]==w[27*a.neighbor[0]+l];
                    }
                    require(bool(l.dense&(1u<<(6+f)))==match,"incorrect tensor face selection");
                    if(match) ++packed;
                    else ++unequal;
                }
                if(f%2==1 && j>=0 && l.next[f-1]>=0 && l.scale[0]!=l.scale[1]) ++opposing;
            }
            if(l.first>=0) { dense++; active.insert(l.first); }
        }
        if(pass>=10) require(packed>0 && (pass==10 ? !unequal : unequal>0),"face coverage");
        if(pass>=6 && pass<=8) require(opposing>0,"missing distinct opposing scales");
        if(pass>=4 && pass<=8) require(dense==n && int(active.size())==n,"mixed centre mistaken for a pure phase");
        if(pass==0 || pass==3) require(dense>int(active.size()),"expected repeated pure-phase block layouts");
        readBlocks();
        matrix.precondition(dp.data(),b.data());
        auto pre=b.download();
        for(int c=0;c<n;c++) for(int i=0;i<8;i++) {
            double value=0;
            if(layout[c].first<0)
                value=pre[c].v[i]*layout[c].scale[0]*(18+12*std::popcount(unsigned(i)));
            else for(int j=0;j<8;j++)
                value+=diag.at(layout[c].first).col[j][i]*pre[c].v[j];
            closeTo(value,p[c].v[i],1e-10,"shared block inverse");
        }
        matrix.multiply(dp.data(),b.data());
        auto compact=b.download();
        applyMixed(g,dp.data(),dw.data(),grad.data(),b.data());
        auto reference=b.download();
        double maxErr=0;
        for(int c=0;c<n;c++) for(int j=0;j<8;j++) {
            closeTo(compact[c].v[j],reference[c].v[j],1e-11,"compact pressure");
            maxErr=std::max(maxErr,std::abs(compact[c].v[j]-reference[c].v[j]));
        }
        std::cout<<"compact="<<pass<<" max="<<maxErr<<" dense="<<dense<<" unique="<<active.size()<<" bytes="<<matrix.matrixBytes()<<'\n';
    }
    for(auto& m:p) m={{1}};
    dp.upload(p);
    applyMixed(g,dp.data(),dw.data(),grad.data(),b.data());
    for(auto m:b.download()) for(double a:m.v) closeTo(a,0,1e-12,"constant pressure null mode");
}
