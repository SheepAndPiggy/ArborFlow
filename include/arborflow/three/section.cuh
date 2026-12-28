#pragma once
#include "solver.cuh"

namespace arborflow::three {
// Unit density. Pressure has the same gauge as a fixed volume probe.
// The valid flag applies to that pressure only.
template<class T> struct SectionReference {
    T pressure,dynamicPressure,valid;
};
template<class T> struct WallCoefficients {
    T cp,cf,pressureValid,shearValid;
};
template<class T> struct FrictionZero {
    T station,slope,kind,regular;
};

// One open, ordered section, upstream to downstream. Supply a fixed
// increasing material abscissa such as reference x/c. Inputs and outputs
// reside on the device. The tangent follows the posed geometry.
template<class T>
void sectionCoefficients(const SurfaceSample<T>* samples,const double* stations,int count,
                         const SectionReference<T>* reference,WallCoefficients<T>* out);

// A strict sign transition in [i,i+1] is assigned to i. Kind is -1
// for + to - and +1 for - to +. An exact isolated crossing at a node
// is reported once with regular=0 and no derivative. No compaction.
template<class T>
void frictionZeros(const WallCoefficients<T>* coefficients,const double* stations,int count,
                   FrictionZero<T>* out);
} // namespace arborflow::three
