#pragma once
#include "grid.cuh"
#include "three/mixed.cuh"
#include <memory>

namespace arborflow::three::resolved {

// Direct inverse of the fixed channel's B Pn M^{-1} B^T. Input: assembled
// weak divergence (compatible, zero sum of mean modes). Gauge: zero
// horizontal mean of the even condensed trace on the two mortars.
class Poisson {
public:
    explicit Poisson(Mesh mesh);
    ~Poisson();
    void solve(const Pressure* rhs,Pressure* solution);
    std::size_t bytes() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace arborflow::three::resolved
