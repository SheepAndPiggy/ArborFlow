#pragma once
#include "common.cuh"

namespace arborflow::three::sharp {

// Signed net material-wall sweep in every fixed background leaf, measured
// in world coordinates. Interior layer boundaries have cancelling sweeps.
template<class T> class Sweep {
public:
    const common::Measure<T>* build(Region<T> before,Region<T> after);
private:
    gpu::DeviceArray<common::Measure<T>> volume_;
    gpu::DeviceArray<int> status_;
};

} // namespace arborflow::three::sharp
