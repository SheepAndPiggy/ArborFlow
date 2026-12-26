#pragma once
#include "basis.cuh"
#include <diffibm/three/boundary.cuh>
#include <MeshIR.hpp>

namespace diffibm::three {
// Use an open pair of plates as the refinement input. The physical
// boundary is evaluated separately, including across tangential seams.
inline mesh::Geometry channelPlates(double shift=0) {
    mesh::Geometry m;
    for(double y:{.25+shift,.75+shift}) {
        unsigned v=m.positions.size();
        for(int j=0;j<4;j++) m.positions.push_back({double(j%2),y,double(j/2)});
        m.triangles.push_back({v,v+1,v+2});
        m.triangles.push_back({v+1,v+3,v+2});
    }
    return m;
}
template<class T>
__global__ void plateGeometry(Grid g,double eps,Boundary<T>* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=g.count*nodes) return;
    double d=g.cells[k/nodes].node(k%nodes).y-.5;
    Boundary<T> b{};
    b.normal.y=d<0 ? 1 : -1;
    out[k]=moments(b,T(.25-fabs(d)),eps);
}
template<class T>
void stationaryPlates(Grid g,const Frame*,double eps,const int*,double,Boundary<T>* out) {
    plateGeometry<<<blocks(g.count*nodes),threads>>>(g,eps,out);
}
} // namespace diffibm::three
