#include "pressure.cuh"
#include "check.hpp"
#include <random>
#include <algorithm>
using namespace arborflow;

__global__ void identities(const Cell* grid, int n, const Vector* u,
                           const Modes* p, double* error, double* norm) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=n) return;
    auto b=transpose(grid[c],c,u);
    norm[c]=dot(b,b);
    double sum=0;
    for(int k=0;k<9;k++) {
        auto g=gradient(grid[c],c,k%3,k/3,p);
        auto v=u[9*c+k];
        sum+=weight(k%3)*weight(k/3)*(g.x*v.x+g.y*v.y);
    }
    error[c]=sum-dot(p[c],b);
}
// Check the fused operator against the two distinct gradient/divergence
// kernels on discontinuous pressure data with nodal coefficient jumps.
__global__ void explicitGradient(const Cell* cells, int size, const Modes* p,
                                 const Dual* w, Vector* u) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=size) return;
    auto g=gradient(cells[k/9],k/9,k%3,k/3%3,p);
    u[k]={w[k].v*g.x,w[k].v*g.y};
}
__global__ void compareSchur(const Cell* cells, int count, const Modes* p,
                             const Dual* w, const Vector* u, double* errors) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=count) return;
    auto diff=schur(cells[c],c,p,w)-transpose(cells[c],c,u);
    errors[c]=sqrt(dot(diff,diff));
}
int main() {
    std::cout<<std::unitbuf;
    constexpr int n=13*13;
    auto grid=makeGrid(13);
    std::mt19937 gen(2026);
    auto next=[&](){ return std::uniform_real_distribution<double>(-1.,1.)(gen); };
    std::vector<Velocity> field(9*n);
    std::vector<Vector> values(9*n);
    std::vector<Modes> modes(n);
    for(auto& m:modes) m={next(),next(),next(),next()};
    for(int k=0;k<9*n;k++) {
        field[k]={{next(),next()},{next(),next()}};
        values[k]={field[k].x.v,field[k].y.v};
    }
    gpu::DeviceArray<Vector> u;
    gpu::DeviceArray<Modes> p;
    gpu::DeviceArray<double> error(n), norm(n);
    u.upload(values);
    p.upload(modes);
    auto check=[&](){
        identities<<<blocks(n),threads>>>(grid.data(),n,u.data(),p.data(),error.data(),norm.data());
        double e=0, residual=0;
        for(double v:error.download()) e+=v;
        for(double v:norm.download()) residual+=v;
        std::cout<<"adjoint="<<e<<" weak_rms="<<sqrt(residual/n)<<'\n';
        closeTo(e,0,1e-11,"mass adjoint");
        return sqrt(residual/n);
    };
    require(check()>0.1,"nontrivial divergence");
    std::vector<Dual> coeff(9*n);
    for(auto& x:coeff) x=std::pow(10.,2*(next()-1));
    gpu::DeviceArray<Dual> w;
    w.upload(coeff);
    explicitGradient<<<blocks(9*n),threads>>>(grid.data(),9*n,p.data(),w.data(),u.data());
    compareSchur<<<blocks(n),threads>>>(grid.data(),n,p.data(),w.data(),u.data(),error.data());
    double worst=0;
    for(double e:error.download()) {
        closeTo(e,0,1e-12,"fused Schur complement");
        worst=std::max(worst,e);
    }
    std::cout<<"max_Schur_error="<<worst<<'\n';
    gpu::DeviceArray<Velocity> f, a(9*n), b(9*n);
    f.upload(field);
    gpu::DeviceArray<Velocity> flux(9*n);
    massFlux(grid.data(),n,f.data(),flux.data());
    // Even before pressure correction both normal traces must coincide.
    auto fluxValues=flux.download();
    auto cells=grid.download();
    for(int c=0;c<n;c++) {
        for(int t=0;t<3;t++) {
            auto x=fluxValues[9*c+3*t+2].x;
            auto y=fluxValues[9*c+6+t].y;
            auto xn=fluxValues[9*cells[c].neighbor[1]+3*t].x;
            auto yn=fluxValues[9*cells[c].neighbor[3]+t].y;
            closeTo(std::abs(x.v-xn.v)+std::abs(y.v-yn.v),0,1e-14,"RT1 normal traces");
            closeTo(std::abs(x.d-xn.d)+std::abs(y.d-yn.d),0,1e-14,"RT1 tangent traces");
        }
    }
    predict(grid.data(),n,f.data(),f.data(),flux.data(),0.,1.,a.data());
    predict(grid.data(),n,f.data(),f.data(),flux.data(),0.01,1.,b.data());
    auto adv=a.download(), visc=b.download();
    double sx=0,sy=0,dissipation=0,tx=0,ty=0;
    for(int k=0;k<9*n;k++) {
        double w=(k%3==1 ? 4. : 1.)*(k/3%3==1 ? 4. : 1.)/36/n;
        auto v=visc[k], q=adv[k], z=field[k];
        sx+=w*(v.x.v-z.x.v);
        sy+=w*(v.y.v-z.y.v);
        tx+=w*(q.x.v-z.x.v);
        ty+=w*(q.y.v-z.y.v);
        dissipation+=w*((v.x.v-q.x.v)*z.x.v+(v.y.v-q.y.v)*z.y.v);
    }
    std::cout<<"momentum="<<hypot(sx,sy)<<" diffusion_power="<<dissipation<<'\n';
    closeTo(hypot(sx,sy)+hypot(tx,ty),0,1e-11,"periodic momentum");
    require(dissipation<0,"SIPG dissipation");
    Projection solver(n);
    gpu::DeviceArray<Boundary> band(9*n);
    gpu::DeviceArray<int> step(1);
    step.fillBytes(0);
    Motion body;
    body.radius={0.2,1};
    measure(grid.data(),n,body,1,step.data(),0,band.data());
    solver.prepare(grid.data(),band.data());
    solver.project(grid.data(),f.data(),350,1e-13,true);
    auto corrected=f.download();
    Convergence status;
    auto read=[&](){
        gpu::check(cudaMemcpy(&status,solver.status(),sizeof(status),cudaMemcpyDeviceToHost),"PCG status");
    };
    read();
    std::cout<<"PCG iterations="<<status.maxIterations<<" failures="<<status.failures<<'\n';
    require(!status.failures,"PCG failed");
    for(int t=0;t<2;t++) {
        for(int k=0;k<9*n;k++) {
            auto v=corrected[k];
            values[k]=t ? Vector{v.x.d,v.y.d} : Vector{v.x.v,v.y.v};
        }
        u.upload(values);
        require(check()<1e-9,"projected divergence");
    }
    f.upload(field);
    solver.project(grid.data(),f.data(),1,1e-12,false);
    read();
    require(status.failures==1,"iteration limit must be detected");
}
