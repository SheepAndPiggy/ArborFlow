#pragma once
#include "mixed.cuh"

namespace diffibm::three {
struct Block {
    double col[8][8]; // col[j][i] = row i, column j
};
// Matching constant-mobility faces have only two entries per row.
// Keep the full matrices solely for nonuniform and hanging interfaces.
struct Stencil {
    int first;
    unsigned dense;
    double scale[6];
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
        const Face& face=a.grid.face(c,dir);
        int j=face.neighbor[0];
        if(st.scale[dir]>0) {
            int b=1<<(dir/2);
            double v=3*x[j].v[i]-(dir%2 ? 2*rt3 : -2*rt3)*x[j].v[i^b];
            r+=st.scale[dir]*((i&b) ? v : -v);
        } else if(face.piece!=4) {
            r+=row(a.data[st.offset(dir)],i,x[j]);
        } else {
            for(int q=0;q<4;q++) {
                int id=face.neighbor[q];
                r+=transposeRow(a.data[a.layout[id].offset(dir^1)],i,x[id]);
            }
        }
    }
    return r;
}
} // namespace diffibm::three
