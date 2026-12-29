#include "three/resolved/operators.cuh"
#include "check.hpp"
#include <vector>
#include <random>
#include <algorithm>
#include <iomanip>
using namespace arborflow::three;
using namespace arborflow::three::resolved;
namespace {
__global__ void apply(Mesh m,const Pressure* p,const Point* u,Point* du,Pressure* b) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<m.links.count) b[k]=negativeDivergence(m,u,k);
    if(k<m.links.count*nodes) du[k]=grad(m,p,k/nodes,k%nodes);
}

template<class T> std::vector<T> copy(const T* data,int n) {
    std::vector<T> x(n);
    gpu::check(cudaMemcpy(x.data(),data,sizeof(T)*n,cudaMemcpyDeviceToHost),"read grid");
    return x;
}
void verify(Layout l) {
    ChannelGrid mesh(l);
    auto m=mesh.view();
    int n=l.count();
    auto faces=copy(m.links.faces,6*n);
    auto keys=copy(m.links.mortars,2*l.plane());
    auto layers=copy(m.layers,l.layers());
    int walls=0,large=0;
    long double volume=0,area=0;
    for(int c=0;c<n;c++) {
        auto a=layers[m.layerIndex(c)];
        volume+=a.volume;
        for(int f=0;f<6;f++) {
            const auto& edge=faces[6*c+f];
            int axis=f/2;
            auto x=a.point(c,13);
            x[axis]+=(f%2-.5)*a.h[axis];
            if(edge.piece==plate) {
                ++walls;area+=a.h.x*a.h.z;
                require(axis==1 && a.wall==(2*(f%2)-1),"wall side");
                closeTo(x.y,2.*(f%2),2.e-14,"wall position");
                continue;
            }
            if(edge.piece==4) {
                ++large;
                require(axis==1 && keys.at(edge.mortar)==6*c+f,"mortar orientation");
            }
            for(int q=0;q<edge.count();q++) {
                int j=edge.neighbor[q];
                require(j>=0 && j<n,"missing neighbor");
                auto z=layers[m.layerIndex(j)];
                auto y=z.point(j,13);
                auto& back=faces.at(6*j+(f^1));
                require(back.neighbor[back.piece==4?edge.piece:0]==c,"nonreciprocal face");
                require(back.mortar==edge.mortar,"mortar mismatch");
                if(edge.piece==4) {
                    require(back.piece==q,"quadrant order");
                    closeTo(z.h.x*z.h.z,.25*a.h.x*a.h.z,1.e-14,"subface area");
                }
                if(edge.piece>=0 && edge.piece<4) continue;
                y[axis]-=(f%2-.5)*z.h[axis];
                for(int d=0;d<3;d++) {
                    double diff=y[d]-x[d];
                    if(edge.piece==4 && d!=1) diff-=((q>>(d==2))%2-.5)*z.h[d];
                    if(d!=1) diff=std::remainder(diff,d==0 ? l.lx : l.lz);
                    closeTo(diff,0,2.e-14,"physical face alignment");
                }
            }
        }
    }
    require(walls==8*l.plane() && large==2*l.plane(),"wall and mortar counts");
    closeTo(double(area),2*l.lx*l.lz,1.e-11,"plate area");
    closeTo(double(volume),2*l.lx*l.lz,1.e-11,"volume");

    std::mt19937 gen(19032);
    std::uniform_real_distribution<double> rnd(-1.,1.);
    std::vector<Pressure> p(n);
    std::vector<Point> u(n*nodes);
    for(auto& v:p) for(auto& x:v.v) x=rnd(gen);
    for(int i=0;i<n*nodes;i++)
        if(!layers[m.layerIndex(i/nodes)].fixed(i%nodes))u[i]={rnd(gen),rnd(gen),rnd(gen)};
    gpu::DeviceArray<Pressure> dp,b(n);
    gpu::DeviceArray<Point> du,gradient(n*nodes);
    dp.upload(p);du.upload(u);
    apply<<<blocks(n*nodes),threads>>>(m,dp.data(),du.data(),gradient.data(),b.data());
    auto v=gradient.download();
    auto d=b.download();
    long double massError=0,work=0;
    for(int c=0;c<n;c++) {
        auto& a=layers[m.layerIndex(c)];
        massError+=d[c].v[0];
        for(int j=0;j<8;j++)work-=p[c].v[j]*d[c].v[j];
        for(int i=0;i<nodes;i++) for(int j=0;j<3;j++)
            work+=a.volume*mass(i)*v[nodes*c+i][j]*u[nodes*c+i][j];
    }
    std::cout<<"leaves="<<l.leaves()<<" elements="<<n<<" mortars="<<large
             <<" mass="<<double(massError)<<" adjoint="<<double(work)<<'\n';
    closeTo(massError,0.,2.e-12,"mass conservation");
    closeTo(work,0.,2.e-12,"B=G^T M");
    for(auto& x:p) x={{1.}};
    dp.upload(p);
    apply<<<blocks(n*nodes),threads>>>(m,dp.data(),du.data(),gradient.data(),b.data());
    for(auto r:gradient.download()) for(int j=0;j<3;j++) closeTo(r[j],0.,1.e-14,"constant pressure");
}
}
int main() {
    std::cout<<std::setprecision(10);
    verify({3,5,1,1,1,1.,4.,3.});
    verify({4,3,2,2,3,1.25,4.,4.});
    verify({7,8,5,3,2,1.28});
    verify({16,12,6,4,2,1.16});
}
