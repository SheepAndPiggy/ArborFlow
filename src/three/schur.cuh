#pragma once
#include "mixed.cuh"

namespace arborflow::three {
struct Block {
    double col[8][8]; // col[j][i] = row i, column j
};
// Matching constant-mobility faces have only two entries per row.
// Keep the full matrices solely for nonuniform and hanging interfaces.
struct Stencil {
    int first;
    unsigned dense;
    // j for a constant matching face, -2-j for a stored block,
    // -1 for four transposed fine-side blocks. Any two faces of the
    // same parity share an edge, so their constant values coincide.
    int next[6];
    double scale[2];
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
