#include "wall.cuh"

namespace arborflow {
namespace {
// Interpolate the half-cell lattice. At shared GLL nodes average the two
// (or four) independent DG traces before evaluating a continuous interpolant.
__device__ Velocity trace(const int* inverse, int n, int x, int y, const Velocity* field) {
    int a=x/2, b=y/2, left=(a+n-1)%n, below=(b+n-1)%n;
    Velocity v=field[9*inverse[b*n+a]+3*(y%2)+x%2];
    if(x%2==0) v=v+field[9*inverse[b*n+left]+3*(y%2)+2];
    if(y%2==0) v=v+field[9*inverse[below*n+a]+6+x%2];
    if(x%2==0 && y%2==0) v=v+field[9*inverse[below*n+left]+8];
    return v*((x%2 ? 1. : 0.5)*(y%2 ? 1. : 0.5));
}
// Keys cubic convolution (a=-1/2). The first derivative agrees across
// stencil changes, and quadratic data on a straight probe are reproduced.
__device__ void cubic(Dual s, Dual* w) {
    w[0]=-0.5*s*(1-s)*(1-s);
    w[1]=1+s*s*(1.5*s-2.5);
    w[2]=s*(0.5+s*(2-1.5*s));
    w[3]=-0.5*s*s*(1-s);
}
__device__ Velocity sample(const int* inverse, int n, const Velocity* field, Dual x, Dual y,
                           const Boundary* band, bool& valid) {
    int i=int(floor(x.v)), j=int(floor(y.v));
    Dual wx[4],wy[4];
    cubic(x-i,wx);
    cubic(y-j,wy);
    Velocity v{};
    for(int l=0;l<4;l++) {
        Velocity row{};
        for(int m=0;m<4;m++) {
            int a=i+m-1, b=j+l-1;
            int xi=(a%(2*n)+2*n)%(2*n), yi=(b%(2*n)+2*n)%(2*n);
            int node=9*inverse[n*(yi/2)+xi/2]+3*(yi%2)+xi%2;
            // A second surface may intercept the probe in a narrow gap.
            // Reject the stencil instead of using solid or mixed samples.
            if(band[node].mu0.v<1-1e-12) valid=false;
            row=row+trace(inverse,n,xi,yi,field)*wx[m];
        }
        v=v+row*wy[l];
    }
    return v;
}
__device__ Dual tangential(Velocity v, Velocity n) { return v.y*n.x-v.x*n.y; }

__device__ Dual probe(const Boundary& b, double r, double x, double y,
                      const int* inverse, int n, const Velocity* field,
                      const Boundary* band, bool& valid) {
    Dual offset=r-b.distance;
    auto u=sample(inverse,n,field,(x+b.normal.x*offset)*(2*n),(y+b.normal.y*offset)*(2*n),band,valid);
    return tangential(u-b.wall-b.wallNormalDerivative*offset,b.normal)/r;
}
__global__ void correctTangential(const Cell* cells, const int* inverse, int n, double width,
                                  const Boundary* band, const Velocity* field, Velocity* dst) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=9*n*n) return;
    dst[k]=field[k];
    auto b=band[k];
    auto cell=cells[k/9];
    double eps=width*cell.h;
    Dual d=b.distance;
    if(d.v>=eps || (d.v<0 && b.extension.v==0)) return;
    double x=cell.x+0.5*cell.h*(k%3), y=cell.y+0.5*cell.h*(k/3%3);
    double r=eps+1.5*cell.h;
    bool valid=true;
    Dual m1=probe(b,r,x,y,inverse,n,field,band,valid);
    Dual m2=probe(b,r+cell.h,x,y,inverse,n,field,band,valid);
    if(!valid) return;
    Dual curvature=(m2-m1)/cell.h;
    Dual slope=m1-r*curvature;
    Dual g=d*(slope+d*curvature);
    // Lift out the no-slip quadratic before applying kernel moments to the
    // residual. Fade the residual to zero at the wall and the ghost extension
    // to zero inside the solid. Keep the normal BDIM component unchanged.
    Dual q=d/eps;
    Dual current=tangential(dst[k]-b.wall,b.normal);
    Dual delta;
    if(d.v>=0) {
        Dual residual=current-b.mu0*g-b.mu1*(slope+2*d*curvature);
        delta=g+q*q*(3-2*q)*residual-current;
    } else {
        delta=b.extension*(g-current);
    }
    dst[k]=dst[k]+Velocity{-b.normal.y,b.normal.x}*delta;
}
// Recover the derivative at the wall from the *projected* flow. Fit a
// cubic through no slip and three fluid samples, including wall strain.
__global__ void shear(const int* inverse, int n, double width, Dual nu,
                      const Boundary* band, const Velocity* field, Node* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=9*n*n) return;
    auto b=band[k];
    double h=1./n;
    if(fabs(b.distance.v)>=width*h || (b.mu0.v==1 && b.mu0.d==0)) return;
    double x=out[k].x, y=out[k].y, r=(width+1.5)*h;
    bool valid=true;
    Dual a=probe(b,r,x,y,inverse,n,field,band,valid);
    Dual m=probe(b,r+h,x,y,inverse,n,field,band,valid);
    Dual z=probe(b,r+2*h,x,y,inverse,n,field,band,valid);
    if(!valid) return;
    double s=r/h;
    Dual slope=a-s*(m-a)+0.5*s*(s+1)*(z-2*m+a);
    out[k].shearValid=true;
    out[k].wallShear=nu*(slope+b.wallStrain);
}

}
void reconstruct(const Cell* cells, const int* inverse, int n, double width,
                 const Boundary* band, const Velocity* projected, Velocity* physical) {
    correctTangential<<<blocks(9*n*n),threads>>>(cells,inverse,n,width,band,projected,physical);
    gpu::check(cudaGetLastError(),"wall reconstruction");
}
void recoverShear(const int* inverse, int n, double width, Dual viscosity,
                  const Boundary* band, const Velocity* velocity, Node* result) {
    shear<<<blocks(9*n*n),threads>>>(inverse,n,width,viscosity,band,velocity,result);
    gpu::check(cudaGetLastError(),"wall shear");
}
} // namespace arborflow
