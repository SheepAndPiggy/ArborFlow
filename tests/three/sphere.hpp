#pragma once
#include "three/basis.cuh"
#include <MeshIR.hpp>
#include <cmath>

namespace arborflow::three {
// Position the poles on z and preserve consistent outward winding.
inline mesh::Geometry sphere(Point centre,double r,int rings) {
    mesh::Geometry g;
    g.positions.push_back({centre.x,centre.y,centre.z+r});
    g.positions.push_back({centre.x,centre.y,centre.z-r});
    for(int j=1;j<rings;j++) {
        double t=pi*j/rings;
        for(int i=0;i<2*rings;i++) {
            double a=pi*i/rings;
            g.positions.push_back({centre.x+r*sin(t)*cos(a),centre.y+r*sin(t)*sin(a),
                                   centre.z+r*cos(t)});
        }
    }
    auto id=[=](int j,int i){return unsigned(2+(j-1)*2*rings+i%(2*rings));};
    for(int i=0;i<2*rings;i++) {
        g.triangles.push_back({0,id(1,i),id(1,i+1)});
        g.triangles.push_back({1,id(rings-1,i+1),id(rings-1,i)});
        for(int j=1;j<rings-1;j++) {
            g.triangles.push_back({id(j,i),id(j+1,i),id(j,i+1)});
            g.triangles.push_back({id(j+1,i),id(j+1,i+1),id(j,i+1)});
        }
    }
    return g;
}
} // namespace arborflow::three
