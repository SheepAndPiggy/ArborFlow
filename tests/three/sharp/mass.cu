#include "three/sharp/modal.cuh"
#include "check.hpp"
#include <algorithm>
#include <array>
#include <iomanip>
#include <vector>

using namespace arborflow::three;
using namespace arborflow::three::sharp;
using arborflow::Dual;
namespace {
__global__ void mark(octree::OcTreeDeviceView tree,std::uint8_t* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(unsigned(i)<tree.count) {
        auto b=octree::cellBox(tree.grid,tree.codes[i],tree.levels[i]);
        out[i]=b.lo[0]<.5 && b.lo[1]<.5;
    }
}

template<class T> std::vector<T> read(const T* data,int n) {
    std::vector<T> a(n);
    gpu::check(cudaMemcpy(a.data(),data,n*sizeof(T),cudaMemcpyDeviceToHost),"mass audit");
    return a;
}

// Independent integral of (n.x)^p over [0,1]^3 below n.x=d, positive n.
// Shift each subset of coordinates by one, integrate on a simplex.
long double primitive(Point n,long double d,int p) {
    long double total=0.;
    for(int k=0;k<8;k++) {
        long double a=0.,sign=1.;
        for(int j=0;j<3;j++)if((k>>j)&1){a+=n[j];sign=-sign;}
        if(d<=a)continue;
        int choose=1;
        for(int j=0;j<=p;j++) {
            total+=sign*choose*std::pow(a,p-j)*std::pow(d-a,3+j)/(3+j);
            choose=choose*(p-j)/(j+1);
        }
    }
    return total/(2*n.x*n.y*n.z);
}

template<class T> double number(T x) {return x;}
template<> double number(Dual x) {return x.v;}
template<class T> double delta(T) {return 0.;}
template<> double delta(Dual x) {return x.d;}

// Independent dense products on the small verification grids. Check both
// the value and the tangent of the whitened mass against the identity.
struct Diagnostics {
    double condition=0.,residual=0.,sensitivity=0.;
    long double largest=0.,inverse=0.;
};
template<class T>
void verify(const Mass<T>& a,int component,Diagnostics& stats) {
    int first=a.wall?9:0,n=27-first;
    bool normal=a.cubic && component==2;
    long double L[27][27]{},M[27][27]{},dL[27][27]{},dM[27][27]{},b[27][27]{},db[27][27]{};
    for(int i=0;i<n;i++) {
        for(int j=0;j<=i;j++) {
            T v=a.factor[(normal?171:0)+i*(i+1)/2+j];
            L[i][j]=number(v);dL[i][j]=delta(v);
        }
        for(int j=0;j<n;j++) {
            int x=i%3+j%3,y=i/3%3+j/3%3,z=(i+first)/9+(j+first)/9+2*normal;
            T v=a.integral[x+5*y+25*z];
            M[i][j]=number(v);dM[i][j]=delta(v);
        }
    }
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)for(int k=0;k<=i;k++) {
        b[i][j]+=L[i][k]*M[k][j];
        db[i][j]+=L[i][k]*dM[k][j]+dL[i][k]*M[k][j];
    }
    long double norm=0,inv=0;
    for(int i=0;i<n;i++) {
        long double r=0,s=0;
        for(int j=0;j<n;j++) {
            long double aij=0.,dij=0.,cij=0.;
            for(int k=0;k<n;k++) {
                aij+=b[i][k]*L[j][k];dij+=db[i][k]*L[j][k]+b[i][k]*dL[j][k];
                cij+=L[k][i]*L[k][j];
            }
            r+=fabsl(M[i][j]);s+=fabsl(cij);
            closeTo(double(aij),double(i==j),1.e-6,"whitened mass");
            closeTo(double(dij),0.,1.e-4,"whitened tangent");
            stats.residual=std::max(stats.residual,double(fabsl(aij-(i==j))));
            stats.sensitivity=std::max(stats.sensitivity,double(fabsl(dij)));
        }
        norm=std::max(norm,r);inv=std::max(inv,s);
    }
    stats.condition=std::max(stats.condition,double(norm*inv));
    stats.largest=std::max(stats.largest,norm);
    stats.inverse=std::max(stats.inverse,inv);
}

template<class T>
double check(octree::OcTreeDeviceView g,mesh3d::FacePatchView3D table,Vec<T> n,
           const std::vector<T>& cuts,bool cubic,bool aligned,double threshold) {
    gpu::DeviceArray<T> data;
    data.upload(cuts);
    Slab<T> slab{n,data.data(),int(cuts.size()-1)};
    SlabMesh<T> grid;
    auto m=grid.build(g,table,slab);
    Aggregates<T> aggregate;
    auto part=aggregate.build(g,slab,m,threshold);
    ModalSpace<T> space;
    auto mesh=space.build(part,slab,{1.,0.,0.},slab.layers/2,cubic);
    auto mass=read(mesh.mass,part.count);
    auto groups=read(part.groups,part.count);
    auto cells=read(m.cells,m.count);
    std::vector<std::array<long double,5>> powers(slab.layers);
    Diagnostics stats;
    for(int i=0;i<part.count;i++) {
        auto& a=mass[i];
        closeTo(number(a.integral[0]),number(groups[i].volume),2.e-13,"metric volume");
        closeTo(delta(a.integral[0]),delta(groups[i].volume),1.e-11,"metric tangent");
        verify(a,0,stats);
        if(a.cubic)verify(a,2,stats);
        if(aligned) {
            for(int k=0;k<7;k++)for(int j=0;j<5;j++)for(int l=0;l<5;l++) {
                double exact=number(groups[i].volume)/((l+1)*(j+1)*(k+1));
                if(l%2 || j%2 || (!a.wall && k%2))exact=0;
                closeTo(number(a.integral[l+5*j+25*k]),exact,2.e-13,"tensor exactness");
            }
        } else {
            auto& chart=a.chart;
            double q[4]{};
            for(int j=0;j<3;j++) {
                q[3]+=number(n[j])*number(chart.origin[j]);
                double square=0.;
                for(int l=0;l<3;l++) {
                    double v=number(chart.grad.e[j][l]);
                    square+=v*v;q[j]+=v*number(n[l]);
                }
                q[j]/=square;
            }
            auto& sums=powers[cells[groups[i].root].layer];
            for(int p=0;p<=4;p++)for(int j=0;j<(1<<(2*p));j++) {
                int index=0;
                double r=1.;
                for(int k=0;k<p;k++) {
                    int t=(j>>(2*k))&3;
                    r*=q[t];index+=t==0?1:t==1?5:t==2?25:0;
                }
                sums[p]+=r*number(a.integral[index]);
            }
        }
    }
    Point axis{number(n.x),number(n.y),number(n.z)};
    if(!aligned)for(int j=0;j<slab.layers;j++)for(int p=0;p<=4;p++)
        closeTo(powers[j][p],primitive(axis,number(cuts[j+1]),p)-primitive(axis,number(cuts[j]),p),
                2.e-12,"rotated layer moment");
    std::cout<<"leaves="<<g.count<<" pieces="<<m.count<<" groups="<<part.count<<" cubic="<<cubic
             <<" threshold="<<threshold<<" cond_inf="<<stats.condition<<" global_cond="<<stats.largest*stats.inverse
             <<" defect="<<stats.residual<<" tangent="<<stats.sensitivity<<'\n';
    return double(stats.largest*stats.inverse);
}
}
int main() {
    std::cout<<std::unitbuf<<std::setprecision(10);
    octree::OcTreeData tree({{0,0,0},{1,1,1}},{.25,.25,.25});
    auto g=tree.deviceView();
    gpu::DeviceArray<std::uint8_t> split(g.count);
    mark<<<blocks(g.count),threads>>>(g,split.data());
    tree.splitLeaves(split.data());tree.balance();g=tree.deviceView();
    mesh3d::FacePatches3D patches;
    auto f=patches.build(g);
    for(bool cubic:{false,true}) {
        check<double>(g,f,{0.,1.,0.},{.07,.17,.27,.73,.83,.93},cubic,true,.2);
        std::vector<double> levels{.09,.3,11./14+1.e-6,1.254};
        auto merged=check<double>(g,f,{2./7,3./7,6./7},levels,cubic,false,.2);
        auto raw=check<double>(g,f,{2./7,3./7,6./7},levels,cubic,false,0.);
        require(merged<raw,"aggregation failed to improve global conditioning");
        check<Dual>(g,f,{{2./7,-3./7},{3./7,2./7},6./7},
                    {{.23,1.},{.312,1.},{.421,1.},{.824,1.},{.914,1.},{1.017,1.}},cubic,false,.2);
    }
}
