#pragma once
#include "three/basis.cuh"
#include <MeshIR.hpp>
#include <complex>

namespace trefftz {
using namespace arborflow::three;
using Complex=std::complex<double>;

// Geometry and independent unbounded-fluid reference. Only triangles
// and rigid translation are used to assemble the pressure equation.
struct Section {
    double chord,lambda,power;
    double scale() const {
        return chord*(1.-std::pow(lambda/(1.+lambda),power))/(2.*power);
    }
    Complex upper(double angle) const {
        // Normalization z/zeta -> 1 gives the specified far-field speed.
        if(!angle) return {chord,0.};
        if(angle>=pi) return {};
        Complex z=std::polar(1.+lambda,angle)-lambda;
        Complex f=std::pow((z-1.)/(z+1.),power);
        return chord+2.*power*scale()*f/(1.-f);
    }
    double jump(double angle) const {
        return 4.*scale()*(1.+lambda)*sin(angle)-2.*upper(angle).imag();
    }
    double massPlusArea() const {
        return 2.*pi*scale()*scale()*(pow(1.+lambda,2)+(power*power-1.)/3);
    }
};
struct Pose {
    Point first,up;
    Point map(double x,double y,double z) const {
        return {first.x+up.y*x+up.x*y,first.y-up.x*x+up.y*y,z};
    }
    Point vector(double x,double y) const {
        return {up.y*x+up.x*y,-up.x*x+up.y*y,0};
    }
};
inline mesh::Geometry foil(Section a,Pose frame,unsigned panels) {
    mesh::Geometry wall;
    // Oriented from the cusp to the nose on the upper face. Overhang
    // the box ends to avoid a fictitious endcap at either periodic seam.
    for(unsigned j=0;j<2*panels;j++) {
        double theta=j<=panels ? j*pi/panels : (2*panels-j)*pi/panels;
        auto z=a.upper(theta);
        for(double span:{-.1,1.1}) {
            auto p=frame.map(z.real(),j<panels ? z.imag() : -z.imag(),span);
            wall.positions.push_back({p.x,p.y,p.z});
        }
        unsigned v=2*j,t=(v+2)%(4*panels);
        wall.triangles.push_back({v,t,t+1});
        wall.triangles.push_back({v,t+1,v+1});
    }
    return wall;
}
} // namespace trefftz
