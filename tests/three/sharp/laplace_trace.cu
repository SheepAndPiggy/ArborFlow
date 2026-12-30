#include "sharp/cylinder.cuh"
#include "ring_fixture.cuh"
#include "check.hpp"
#include <algorithm>
#include <iomanip>
#include <utility>

using namespace sharp_test;
using arborflow::Dual;
namespace {
constexpr int width=3*nodes;
constexpr int entries=width*(width+1)/2;
__device__ int index(int i,int j) {return i*(i+1)/2+j;}

// An independent certificate on the *full vector space*. Use the
// solver's field evaluator, all axial modes, and a dense Gram matrix.
// Unlike setup, do not separate axial and transverse derivatives.
__global__ void certificate(Space<double> s,const TraceBound<double>* bounds,
                            const int* ids,double factor,int* failures) {
    __shared__ double gram[entries],component[9][width];
    int k=threadIdx.x,c=ids[blockIdx.x],axis=s.domain.mesh.axis;
    auto& m=s.domain;
    auto& g=m.groups[c];
    auto& a=s.mass[c];
    int start=a.wall?a.first():1; // quotient out constant vectors
    int n=3*(nodes-start);
    Field<double> test{};
    test.lift=a.lift;
    if(k<n) {
        int i=start+k/3;
        for(int j=a.first();j<=i;j++)test.coefficient[j][k%3]=a.inverse(i,j,k%3);
    }
    for(int t=k;t<entries;t+=blockDim.x)gram[t]=0.;
    for(int j=0;j<g.count;j++) {
        auto& cell=m.mesh.cells[m.member[g.first+j]];
        for(int l=0;l<cell.count;l++) {
            int id=cell.face[l];
            auto& f=m.mesh.faces[abs(id)-1];
            bool volume=(id>0?1.:-1.)*f.normal[axis]>.5;
            bool face=m.other(c,id)!=-2 && (f.boundary==Boundary::Interior || f.boundary==Boundary::Box);
            // Three axial Gauss points integrate all Q2 gradient products.
            for(int r=face?-1:0;r<(volume?3:0);r++)for(int t=0;t<f.tiles*weak::nq;t++) {
                auto q=f.samples[t];
                Point x=id<0?q.x-f.shift:q.x;
                double w=q.weight;
                if(r>=0) {
                    x[axis]-=cell.height*(.5+(r-1)*sqrt(.15));
                    w*=cell.height*(r==1?4./9.:5./18.);
                } else w*=-.5/(factor*bounds[c].scale(a,q.normal,axis));
                __syncthreads();
                if(k<n) {
                    auto v=evaluate(test,a.chart.local(x),a.chart.grad,a.cubic).grad;
                    if(r>=0) {
                        for(int i=0;i<9;i++)component[i][k]=v.col[i/3][i%3];
                    } else {
                        Point z=v.col[0]*q.normal.x+v.col[1]*q.normal.y+v.col[2]*q.normal.z;
                        for(int i=0;i<3;i++)component[i][k]=z[i];
                    }
                }
                __syncthreads();
                for(int b=k;b<n*n;b+=blockDim.x) {
                    int i=b/n,j=b%n;
                    if(i<j)continue;
                    double v=0.;
                    for(int h=0;h<(r>=0?9:3);h++)v+=component[h][i]*component[h][j];
                    gram[index(i,j)]+=w*v;
                }
            }
        }
    }
    // Test H - sum_f B_f/(2 C_f) >= 0 by a dense LDL^T sweep.
    __syncthreads();
    for(int p=0;p<n;p++) {
        double pivot=gram[index(p,p)];
        if(!(pivot>0. && isfinite(pivot))) {
            if(!k)failures[blockIdx.x]=p+1;
            return;
        }
        for(int b=k;b<n*n;b+=blockDim.x) {
            int i=b/n,j=b%n;
            if(i>=j && j>p)gram[index(i,j)]-=gram[index(i,p)]*gram[index(j,p)]/pivot;
        }
        __syncthreads();
    }
    if(!k)failures[blockIdx.x]=0;
}

// Select representatives by geometry only. Include unequal axial
// intervals, unconstrained Q2, both wall orientations and full boxes.
void verify(Space<double> s,bool requireMixed) {
    auto& m=s.domain;
    auto groups=copy(m.groups,m.count);
    auto cells=copy(m.mesh.cells,m.mesh.count);
    auto members=copy(m.member,m.mesh.count);
    auto mass=copy(s.mass,m.count);
    std::vector<int> pick(7,-1);
    int mixed=0;
    for(int c=0;c<m.count;c++) {
        auto& g=groups[c];
        auto& first=cells[g.root];
        bool unequal=false;
        for(int j=0;j<g.count;j++) {
            auto& a=cells[members[g.first+j]];
            unequal|=std::abs(a.height-first.height)>1.e-12 ||
                     std::abs(a.centre[m.mesh.axis]-first.centre[m.mesh.axis])>1.e-12;
        }
        mixed+=unequal;
        int category=mass[c].rectangular?6:g.wall+1+(unequal?3:0);
        if(pick[category]<0 || g.count>groups[pick[category]].count)pick[category]=c;
    }
    std::vector<int> ids;
    for(int c:pick)if(c>=0)ids.push_back(c);
    require(!ids.empty() && (!requireMixed || mixed>0),"no mixed-height test case");
    gpu::DeviceArray<TraceBound<double>> bounds(m.count);
    traceBounds(s,bounds.data());
    auto test=[&](const std::vector<int>& list,double margin) {
        gpu::DeviceArray<int> selected,failed(list.size());
        selected.upload(list);
        certificate<<<list.size(),256>>>(s,bounds.data(),selected.data(),margin,failed.data());
        gpu::check(cudaGetLastError(),"trace certificate");
        return failed.download();
    };
    auto failed=test(ids,1.+1.e-8);
    for(int i:failed)require(i==0,"trace bound below local gradient quotient");
    // On a box the quadratic along the periodic axis attains the
    // endpoint inequality. A 1% reduction must violate the certificate.
    if(pick[6]>=0)require(test({pick[6]},.99)[0]>0,"undercut box trace bound was accepted");
    std::cout<<"groups="<<m.count<<" unequal="<<mixed<<" blocks_checked="<<ids.size()
             <<" box="<<(pick[6]>=0)<<" axis="<<m.mesh.axis<<'\n';
}

template<class T>
auto coefficients(const std::vector<T>& radii,bool rotating,RingBand band) {
    cylinder::Domain<T> domain(4,1,radii,.4,true,rotating,band);
    auto s=domain.op.space;
    gpu::DeviceArray<TraceBound<T>> bounds(s.domain.count);
    traceBounds(s,bounds.data());
    return std::pair{copy(s.domain.group,s.domain.mesh.count),bounds.download()};
}

void derivative(bool rotating,RingBand band) {
    constexpr double r=.0501,d=.02;
    auto [group,ad]=coefficients<Dual>({{r,d},{r+.017,d},{r+.034,d},3.},rotating,band);
    auto solve=[&](double x){return coefficients<double>({x,x+.017,x+.034,3.},rotating,band);};
    for(double h:{1.e-4,1.e-5,2.e-6}) {
        auto [left,a]=solve(r-h*d);
        auto [right,b]=solve(r+h*d);
        require(group==left && group==right && a.size()==ad.size() && b.size()==ad.size(),"cut changed");
        double total=0.,error=0.;
        for(std::size_t i=0;i<a.size();i++) {
            double fd=(b[i].transverse-a[i].transverse)/(2.*h);
            total+=fd*fd;
            error+=std::pow(fd-ad[i].transverse.d,2);
            require(ad[i].axial.d==0. && a[i].axial==b[i].axial,"spurious axial sensitivity");
        }
        std::cout<<"h="<<h<<" transverse_fd="<<std::sqrt(error/total)<<'\n';
        require(std::isfinite(total) && total>0. && error<1.e-8*total,"trace coefficient derivative");
    }
}

// Even if the size stays unchanged, a different wall radius invalidates
// the local gradient matrices. Compare reuse against fresh assembly.
void rebind() {
    cylinder::Domain<double> a(4,1,{.0501,.067,.093,3.},.35,true,true);
    cylinder::Domain<double> b(4,1,{.05011,.067,.093,3.},.35,true,true);
    int n=b.op.space.domain.count*nodes;
    require(n==a.op.space.domain.count*nodes,"cache test needs unchanged size");
    Momentum<double> reused(a.op),fresh(b.op);
    gpu::DeviceArray<Point> u(n),rhs(n);
    cylinder::Inlet<double> inlet{.3,.0501};
    Transport<double> diffusion{.001,0.,Diffusion::Laplace,Penalty::Trace};
    auto run=[&](Momentum<double>& op) {
        op.initialize(u.data(),inlet,0.);
        op.residual(u.data(),rhs.data(),inlet,0.,0.,diffusion);
        return rhs.download();
    };
    run(reused);
    reused.bind(b.op);
    auto x=run(reused),y=run(fresh);
    for(int i=0;i<n;i++)for(int d=0;d<3;d++)
        require(x[i][d]==y[i][d] && std::isfinite(x[i][d]),"stale normal trace bound");
    for(auto p:{Transport<double>{.001,0.,Diffusion::Symmetric,Penalty::Trace},
                Transport<double>{.001,.5,Diffusion::Laplace,Penalty::Trace}}) {
        bool rejected=false;
        try {reused.residual(u.data(),rhs.data(),inlet,0.,0.,p);}
        catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"unsupported diffusion accepted");
    }
    std::cout<<"rebound="<<n/nodes<<" invalid_transports_rejected=2\n";
}
}

int main() {
    std::cout<<std::unitbuf<<std::setprecision(9);
    for(auto band:{RingBand::Quadratic,RingBand::TangentialCubic})for(bool rotating:{false,true}) {
        std::cout<<"frame="<<rotating<<" cubic="<<(band==RingBand::TangentialCubic)<<'\n';
        for(int axis:{2,0,1}) {
            RingSpace<double> g(8,axis,.5,.5,{.1871,.2071,.2471,.361,.401,.421},true,4,.4,rotating,false,band);
            verify(g.s,true);
        }
        cylinder::Domain<double> open(4,1,{.0501,.067,.093,3.},.35,true,rotating,band);
        verify(open.op.space,false);
        derivative(rotating,band);
    }
    rebind();
}
