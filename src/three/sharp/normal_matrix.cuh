#pragma once
#include "coupling.cuh"

namespace arborflow::three::sharp {

// Optional static-geometry cache of the primal normal matrix. The
// pressure RHS, correction and tangents still use the original pair.
class NormalMatrix {
public:
    template<class T> void build(Coupling<T> op);
    void multiply(const double* p,double* out) const;
    std::size_t bytes() const {
        return sizeof(int)*(offsets_.size()+columns_.size())+sizeof(double)*entries_.size();
    }
private:
    gpu::DeviceArray<int> offsets_,columns_;
    gpu::DeviceArray<double> entries_;
};

} // namespace arborflow::three::sharp
