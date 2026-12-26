#pragma once
#include "mixed.cuh"

namespace diffibm::three {
struct Block {
    double col[8][8]; // col[j][i] = row i, column j
};
struct Matrix {
    Grid grid;
    const Block *diagonal,*coupling,*inverse;
};

// One block-row per leaf, storing a coarse/fine coupling on its fine side.
class Schur {
public:
    void prepare(Grid grid,const double* mobility);
    Matrix view() const { return {grid_,diagonal_.data(),coupling_.data(),inverse_.data()}; }
    void multiply(const Pressure* x,Pressure* y) const;
    void precondition(const Pressure* x, Pressure* y) const;
private:
    Grid grid_{};
    gpu::DeviceArray<Block> diagonal_,coupling_,inverse_;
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
__device__ inline double applyRow(Matrix a,const Pressure* x,int c,int i) {
    double r=row(a.diagonal[c],i,x[c]);
    for(int dir=0;dir<6;dir++) {
        const Face& face=a.grid.face(c,dir);
        if(face.piece!=4) {
            r+=row(a.coupling[6*c+dir],i,x[face.neighbor[0]]);
        } else {
            for(int q=0;q<4;q++) {
                int j=face.neighbor[q];
                r+=transposeRow(a.coupling[6*j+(dir^1)],i,x[j]);
            }
        }
    }
    return r;
}
} // namespace diffibm::three
