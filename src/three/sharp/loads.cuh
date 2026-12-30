#pragma once
#include "momentum.cuh"

namespace arborflow::three::sharp {

// Face-average pressure and outward normal derivative on the fluid side.
// Force and shear use the fluid-on-solid convention at a wall. All
// components use the velocity frame. Internal flux points left to right.
template<class T> struct FaceLoad {
    Vec<T> flux;             // integrated, including pressure
    Vec<T> shear;            // tangential traction per area, walls only
    T pressure,normalDerivative,area; // area in the physical configuration
};

template<class T> struct Balance {
    Vec<T> body,rate,openFlux,wall;
    // The strong Dirichlet constraint absorbs this discrete force.
    // On a free cell the same expression is the momentum defect.
    __device__ Vec<T> reaction() const {return body-rate-openFlux;}
};

template<class T> class Advance;
template<class T> class TipAdvance;
template<class T> class Loads {
public:
    const FaceLoad<T>* faces() const {return faces_.data();}
    const Balance<T>* cells() const {return cells_.data();}
    const T* pressureShift() const {return shift_.data();}
private:
    friend class Advance<T>;
    friend class TipAdvance<T>;
    Vec<T>* prepare(int count) {
        force_.resizeDiscard(2ull*count);
        return force_.data();
    }
    void assemble(Coupling<T> op,const T* pressure,const Vec<T>* acceleration,
                  const Exchange<T>* exchange,T meanPressure,const AffineStage<T>* map=nullptr);
    gpu::DeviceArray<Vec<T>> force_;
    gpu::DeviceArray<FaceLoad<T>> faces_;
    gpu::DeviceArray<Balance<T>> cells_;
    gpu::DeviceArray<T> shift_;
};

} // namespace arborflow::three::sharp
