#include <algorithm>
#include "mesh.cuh"
#include "check.hpp"
using namespace arborflow;
int main() {
    constexpr int n=23;
    auto grid=makeGrid(n);
    auto cells=grid.download();
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    gpu::DeviceArray<Boundary> boundary(9*n*n);
    Motion m;
    m.radius={3./n,1};
    m.x0=0; m.y0=0;
    measure(grid.data(),n*n,m,1,step.data(),1,boundary.data());
    auto values=boundary.download();
    int wallCount=0;
    for(int k=0;k<n*n;k++) {
        Cell c=cells[k];
        for(int f=0;f<4;f++) {
            auto q=cells.at(c.neighbor[f]);
            require(q.neighbor[f^1]==k,"reciprocal neighbors");
            double dx=q.x-c.x, dy=q.y-c.y;
            closeTo(dx-std::round(dx),((f==1)-(f==0))*c.h,1e-14,"periodic x");
            closeTo(dy-std::round(dy),((f==3)-(f==2))*c.h,1e-14,"periodic y");
        }
        for(int j=0;j<9;j++) {
            auto b=values[9*k+j];
            double x=c.x+0.5*c.h*(j%3), y=c.y+0.5*c.h*(j/3);
            double d=std::hypot(x-std::round(x),y-std::round(y))-m.radius.v;
            closeTo(b.distance.v,std::clamp(d,-2*c.h,c.h),2e-14,"circle distance");
            if(std::abs(d)<1e-14) {
                closeTo(b.mu0.v,0.5,1e-13,"zeroth moment");
                closeTo(b.mu1.v,c.h*(0.25-1/(pi*pi)),1e-14,"first moment");
                closeTo(b.mu0.d,-1/c.h,1e-11,"radius derivative");
                ++wallCount;
            }
        }
    }
    require(wallCount>0,"missing wall probes");
    int one=1;
    step.upload(&one,1);
    m.stretch={0.14,1};
    m.radius={0.14,0};
    auto sample=[&](double delta){
        Motion p=m;
        p.stretch.v+=delta;
        measure(grid.data(),n*n,p,1,step.data(),0.2,boundary.data());
        return boundary.download();
    };
    auto ref=sample(0), left=sample(-1e-6), right=sample(1e-6);
    int probes=0;
    for(size_t k=0;k<ref.size();k++) {
        auto b=ref[k];
        if(b.mu0.v<0.001 || b.mu0.v>0.999) continue;
        ++probes;
        auto base=9*(k/9);
        auto x0=ref[base+3].wall,x1=ref[base+5].wall;
        auto y0=ref[base+1].wall,y1=ref[base+7].wall;
        double dx=n*(x1.x.v-x0.x.v),dy=n*(y1.y.v-y0.y.v);
        closeTo(dx+dy,0,1e-13,"solenoidal wall");
        closeTo(b.wallNormalDerivative.x.v,dx*b.normal.x.v+n*(y1.x.v-y0.x.v)*b.normal.y.v,
                1e-13,"wall normal derivative");
        closeTo(b.mu0.d,(right[k].mu0.v-left[k].mu0.v)/2e-6,2e-8,"mu0 tangent");
        closeTo(b.mu1.d,(right[k].mu1.v-left[k].mu1.v)/2e-6,1e-9,"mu1 tangent");
        closeTo(b.normal.x.d,(right[k].normal.x.v-left[k].normal.x.v)/2e-6,1e-8,"normal tangent");
        double x=cells[k/9].x+0.5/n*(k%3)-m.speed.v*0.2;
        double y=cells[k/9].y+0.5/n*(k/3%3)-m.heave.v*sin(0.4*pi);
        x-=round(x)+b.distance.v*b.normal.x.v;
        y-=round(y)+b.distance.v*b.normal.y.v;
        double a=exp(m.stretch.v*sin(0.4*pi));
        closeTo(hypot((cos(0.4)*x+sin(0.4)*y)/a,(cos(0.4)*y-sin(0.4)*x)*a),
                m.radius.v,1e-13,"foot on ellipse");
    }
    require(probes>40,"insufficient ellipse probes");
    std::cout<<"geometry grid="<<n<<" wall="<<wallCount<<" ellipse="<<probes<<'\n';
}
