#pragma once
#include "mixed.cuh"

namespace arborflow::three {
struct Block {
    double col[8][8]; // col[j][i] = row i, column j
    __device__ double& gram(int slot,int i,int j) {
        return col[2*slot+j/2][4*(j%2)+i];
    }
    __device__ double gram(int slot,int i,int j) const {
        return col[2*slot+j/2][4*(j%2)+i];
    }
};
// Variable but identical mobility traces separate into a tangential Gram
// matrix and a fixed 2x2 normal lift. Pack four 4x4 matrices in one Block.
// The low six bits mark full blocks, the next six mark packed faces.
struct Stencil {
    int first;
    unsigned dense;
    // j for a constant matching face, -2-j for a stored block,
    // -1 for four transposed fine-side blocks. Any two faces of the
    // same parity share an edge, so their constant values coincide.
    int next[6];
    double scale[2];
    __device__ bool factored(int f) const { return dense & (1u<<(6+f)); }
    __device__ int slot(int f) const {
        return __popc((dense>>6)&((1u<<f)-1));
    }
    __device__ int packedBlock(int slot) const {
        return first+2+__popc(dense&63)+slot/4;
    }
    __device__ int offset(int f) const {
        return first+2+__popc(dense & ((1u<<f)-1));
    }
};
struct Matrix {
    Grid grid;
    const Block* data;
    const Stencil* layout;
};

// One block-row per leaf, storing a coarse/fine coupling on its fine side.
class Schur {
public:
    void prepare(Grid grid,const double* mobility);
    Matrix view() const { return {grid_,data_.data(),layout_.data()}; }
    size_t matrixBytes() const {
        return layout_.size()*sizeof(Stencil)+data_.size()*sizeof(Block);
    }
    size_t ownerBytes() const { return owners_.size()*sizeof(int); }
    void multiply(const Pressure* x,Pressure* y) const;
    void precondition(const Pressure* x, Pressure* y) const;
private:
    Grid grid_{};
    gpu::DeviceArray<Stencil> layout_;
    gpu::DeviceArray<Block> data_;
    gpu::DeviceArray<int> size_{1},owners_;
};

// Remove the axis bit from a tensor-product modal index.
__device__ inline int tangentialMode(int i,int b) {
    return (i&(b-1))|((i>>1)&~(b-1));
}
__device__ inline double row(const Block& a, int i, const Pressure& x) {
    double r=0;
    for(int j=0;j<8;j++) r+=a.col[j][i]*x.v[j];
    return r;
}
__device__ inline double transposeRow(const Block& a,int i,const Pressure& x) {
    double r=0;
    for(int j=0;j<8;j++) r+=a.col[i][j]*x.v[j];
    return r;
}
__device__ inline double simpleDiagonal(const Stencil& st,int i) {
    return st.scale[0]*(18+12*__popc(i));
}
__device__ inline double applyRow(Matrix a,const Pressure* x,int c,int i) {
    const auto& st=a.layout[c];
    double r=st.first<0 ? simpleDiagonal(st,i)*x[c].v[i] : row(a.data[st.first],i,x[c]);
    for(int dir=0;dir<6;dir++) {
        int j=st.next[dir];
        if(j>=0) {
            int b=1<<(dir/2);
            double v=3*x[j].v[i]-(dir%2 ? 2*rt3 : -2*rt3)*x[j].v[i^b];
            r+=st.scale[dir&1]*((i&b) ? v : -v);
        } else if(st.factored(dir)) {
            int axis=dir/2,b=1<<axis;
            int k=st.slot(dir);
            const auto& block=a.data[st.packedBlock(k)];
            int m=tangentialMode(i,b);
            double sum=0;
            for(int t=0;t<4;t++)
                sum+=block.gram(k%4,m,t)*x[-2-j].v[index(axis,t,(i&b)!=0)];
            // An eight-lane group owns one cell. Flip only the normal
            // mode to evaluate [-3, 2s√3; -2s√3, 3] after the Gram.
            double other=__shfl_xor_sync(0xffu<<(threadIdx.x%32/8*8),sum,b,8);
            double v=3*sum-(dir%2 ? 2*rt3 : -2*rt3)*other;
            r+=(i&b) ? v : -v;
        } else if(j!=-1) {
            r+=row(a.data[st.offset(dir)],i,x[-2-j]);
        } else {
            for(int q=0;q<4;q++) {
                int id=a.grid.face(c,dir).neighbor[q];
                r+=transposeRow(a.data[a.layout[id].offset(dir^1)],i,x[id]);
            }
        }
    }
    return r;
}
} // namespace arborflow::three
