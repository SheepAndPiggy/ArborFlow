#include "schur.cuh"

namespace arborflow::three {
namespace {
// Each oriented face is matching, fine or coarse. A fine cell's
// octant supplies all its tangential subface numbers. Equal levels
// have identical h in the complete (non-overset) ArborMesh domain.
constexpr int shapes=729; // 3^6
// One warp classifies a cell. Equality here is exact, including all
// neighbor samples on the face. Never threshold away a small physical jump.
__global__ void classify(Grid grid,const double* w,Stencil* stencil,int* total,int* owners) {
    int k=blockIdx.x*blockDim.x+threadIdx.x, c=k/32, i=k%32;
    if(c>=grid.count) return;
    bool constant=__all_sync(0xffffffff,i>=27 || w[27*c+i]==w[27*c]);
    double mobility=w[27*c];
    bool reusable=constant && (mobility==1. || mobility==minimumMobility);
    int shape=0;
    bool quadrant=false;
    unsigned bits=0;
    if(!i) stencil[c].scale[0]=stencil[c].scale[1]=0.;
    for(int f=0;f<6;f++) {
        int axis=f/2,l=2*(f%2);
        auto& face=grid.face(c,f);
        double a=w[27*c+node(axis,l,0,0)];
        bool same=face.piece<0;
        bool matching=same;
        if(i<9 && same) {
            int j=face.neighbor[0];
            double u=w[27*c+node(axis,l,i%3,i/3)];
            matching=u==w[27*j+node(axis,2-l,i%3,i/3)];
            same=a==u && matching;
        }
        matching=__all_sync(0xffffffff,matching);
        same=__all_sync(0xffffffff,same);
        constant=constant && same;
        if(reusable) {
            if(face.piece<0) reusable=same;
            else if(face.piece==4) {
                // A coarse diagonal includes the external lifts from
                // all four fine traces. A fine lift uses its own w only.
                bool pure=true;
                for(int j=i;j<36;j+=32) {
                    int t=j%9,n=face.neighbor[j/9];
                    pure=pure && w[27*n+node(axis,2-l,t%3,t/3)]==mobility;
                }
                reusable=__all_sync(0xffffffff,pure);
            } else quadrant=true;
            shape=3*shape+(face.piece<0 ? 0 : face.piece==4 ? 2 : 1);
        }
        if(!same && face.piece!=4) bits|=1u<<(matching ? f+6 : f);
        if(i==0) {
            if(same) stencil[c].scale[f&1]=a*grid.cells[c].h;
            int j=face.neighbor[0];
            stencil[c].next[f]=same ? j : face.piece==4 ? -1 : -2-j;
        }
    }
    if(!i) {
        stencil[c].dense=bits;
        if(constant) { stencil[c].first=-1; return; }
        if(reusable) {
            int level=grid.levels[c];
            int octant=quadrant ? (grid.codes[c]>>(3*(grid.unitLevel-level)))&7 : 0;
            int phase=mobility==1. ? 0 : 1;
            int id=(((level-1)*2+phase)*8+octant)*shapes+shape;
            int owner=atomicCAS(owners+id,-1,c);
            if(owner!=-1) { stencil[c].first=-2-owner; return; }
        }
        stencil[c].first=atomicAdd(total,2+__popc(bits&63)+(__popc(bits>>6)+3)/4);
    }
}
// Product of two tangential test functions integrated on a GLL plane.
// q>=0 evaluates the corresponding *coarse* basis on that child.
__device__ Point trace(int m,int d,int q,int axis) {
    if(!(m&(1<<tangential(axis,d)))) return {1.,1.,1.};
    if(q<0) return {-rt3,0.,rt3};
    return q&(1<<d) ? Point{0.,.5*rt3,rt3} : Point{-rt3,-.5*rt3,0.};
}
__device__ Point pairWeights(int m,int n,int axis,int d,int qm,int qn) {
    auto a=trace(m,d,qm,axis), b=trace(n,d,qn,axis);
    return {weight(0)*a.x*b.x, weight(1)*a.y*b.y, weight(2)*a.z*b.z};
}
__device__ double gram(const double* w,int c,int axis,int l,int m,int n,
                       int qm=-1,int qn=-1) {
    auto x=pairWeights(m,n,axis,0,qm,qn);
    auto y=pairWeights(m,n,axis,1,qm,qn);
    double a=0;
    for(int j=0;j<3;j++) {
        double line=0;
        for(int i=0;i<3;i++) line+=x[i]*w[nodes*c+node(axis,l,i,j)];
        a+=line*y[j];
    }
    return a;
}
// Each row of hG for one velocity component has two coefficients on the
// local pressure modes and two on the neighbor's. Accumulate their weighted
// outer products, including exterior lifts. This is exactly B w G.
__global__ void assemble(Matrix a,const double* w,Block* data) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    int c=id/64, i=id%8, j=id/8%8;
    if(c>=a.grid.count) return;
    auto& stencil=a.layout[c];
    if(stencil.first<0) return;
    double h=a.grid.cells[c].h;
    double d=0;
    for(int axis=0;axis<3;axis++) {
        bool u=i&(1<<axis), v=j&(1<<axis);
        if(u && v) d+=8*h*gram(w,c,axis,1,i,j);
        for(int side=0;side<2;side++) {
            int f=2*axis+side, s=2*side-1;
            if(stencil.next[f]>=0) {
                // Matching constant faces are diagonal in both tangential
                // modes. The two lifts sum to [3,2s√3;2s√3,5] times hw.
                if(((i^j)&~(1<<axis))==0)
                    d+=stencil.scale[f&1]*(u!=v ? 2*s*rt3 : u ? 5. : 3.);
                continue;
            }
            auto face=a.grid.face(c,f);
            double own=gram(w,c,axis,side*2,i,j);
            double off=0;
            if(face.piece==-1) {
                double other=stencil.factored(f) ? own : gram(w,face.neighbor[0],axis,2-2*side,i,j);
                double l=u ? -rt3 : -3*s, r=u ? -3*rt3 : -3*s;
                d+=h/6*(own*l*(v ? -rt3 : -3*s)+other*r*(v ? -3*rt3 : -3*s));
                off=h/6*(own*l*(v ? -3*rt3 : 3*s)+other*r*(v ? -rt3 : 3*s));
            } else if(face.piece<4) {
                double l=u ? -4*rt3 : -6*s;
                d+=h/6*own*l*(v ? -4*rt3 : -6*s);
                double cross=gram(w,c,axis,2*side,i,j,-1,face.piece);
                off=h/6*cross*l*(v ? -6*rt3 : 6*s);
            } else {
                if(u && v) d+=2*h*own;
                for(int q=0;q<4;q++) {
                    double small=gram(w,face.neighbor[q],axis,2-2*side,i,j,q,q);
                    d+=h/12*small*(u ? -6*rt3 : -6*s)*(v ? -6*rt3 : -6*s);
                }
            }
            if(stencil.factored(f) && !u && !v) {
                int k=stencil.slot(f),b=1<<axis;
                int m=tangentialMode(i,b);
                int t=tangentialMode(j,b);
                data[stencil.packedBlock(k)].gram(k%4,m,t)=h*own;
            }
            if(stencil.dense&(1u<<f)) data[stencil.offset(f)].col[j][i]=off;
        }
    }
    data[stencil.first].col[j][i]=d;
}

// Invert an SPD 8-by-8 block with one group of 8 threads. Each lane owns
// one row. The positive leading minors make pivoting unnecessary.
__global__ void invert(int n,const Stencil* st,Block* data) {
    int k=blockIdx.x*blockDim.x+threadIdx.x, c=k/8, i=k%8;
    if(c>=n || st[c].first<0) return;
    int pos=st[c].first;
    unsigned mask=0xffu<<(threadIdx.x%32/8*8);
    double row[8];
    for(int j=0;j<8;j++) row[j]=data[pos].col[j][i];
    for(int l=0;l<8;l++) {
        double inverse=1./__shfl_sync(mask,row[l],l,8);
        double factor=(i==l ? 1. : -row[l])*inverse;
        // Column l is eliminated in this sweep. Its slot can hold
        // column l of the identity before applying the row operations.
        row[l]=i==l;
        for(int j=0;j<8;j++) {
            double pivotRow=__shfl_sync(mask,row[j],l,8);
            row[j]=(i==l ? 0. : row[j])+factor*pivotRow;
        }
    }
    for(int j=0;j<8;j++) data[pos+1].col[j][i]=row[j];
}

// Separate launch: no consumer can observe a partially assembled
// block. Kernels applying the matrix need no special shared-row path.
__global__ void resolve(int n,Stencil* stencil) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<n && stencil[c].first< -1)
        stencil[c].first=stencil[-2-stencil[c].first].first;
}

__global__ void product(Matrix a, const Pressure* x, Pressure* y,bool precondition) {
    int k=blockIdx.x*blockDim.x+threadIdx.x, c=k/8, i=k%8;
    if(c>=a.grid.count) return;
    const auto& st=a.layout[c];
    if(precondition)
        y[c].v[i]=st.first<0 ? x[c].v[i]/simpleDiagonal(st,i) : row(a.data[st.first+1],i,x[c]);
    else y[c].v[i]=applyRow(a,x,c,i);
}
}

void Schur::prepare(Grid grid,const double* mobility) {
    grid_=grid;
    int n=grid.count;
    layout_.resizeDiscard(n);
    size_.fillBytes(0);
    owners_.resizeDiscard(grid.unitLevel*2*8*shapes);
    owners_.fillBytes(0xff);
    classify<<<blocks(32*n),threads>>>(grid,mobility,layout_.data(),size_.data(),owners_.data());
    gpu::check(cudaGetLastError(),"classify pressure blocks");
    int stored=size_.download()[0];
    data_.resizeDiscard(stored);
    if(!stored) return;
    assemble<<<blocks(64*n),threads>>>(view(),mobility,data_.data());
    invert<<<blocks(8*n),threads>>>(n,layout_.data(),data_.data());
    resolve<<<blocks(n),threads>>>(n,layout_.data());
    gpu::check(cudaGetLastError(),"assemble pressure blocks");
}
void Schur::multiply(const Pressure* x,Pressure* y) const {
    product<<<blocks(8*grid_.count),threads>>>(view(),x,y,false);
    gpu::check(cudaGetLastError(),"pressure matrix product");
}
void Schur::precondition(const Pressure* x,Pressure* y) const {
    product<<<blocks(8*grid_.count),threads>>>(view(),x,y,true);
    gpu::check(cudaGetLastError(),"pressure block inverse");
}
} // namespace arborflow::three
