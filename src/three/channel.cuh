#pragma once
#include "basis.cuh"
#include <arborflow/three/boundary.cuh>
#include <MeshIR.hpp>
#include <Morton.hpp>

namespace arborflow::three {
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
    // Both traces of an aligned wall must have distance exactly zero,
    // even for non-dyadic root counts. Use the doubled Morton lattice.
    int c=k/nodes,units=g.roots<<(g.unitLevel-1);
    int h=1<<(g.unitLevel-g.levels[c]);
    int y=2*int(morton::compactBits(g.codes[c]>>1))+h*coordinate(k%nodes,1);
    int d=y-units;
    Boundary<T> b{};
    b.normal.y=d<0 ? 1 : -1;
    out[k]=moments(b,T((units-2*abs(d))/(4.*units)),eps);
}
template<class T>
void stationaryPlates(Grid g,const Frame*,double eps,const int*,double,Boundary<T>* out) {
    plateGeometry<<<blocks(g.count*nodes),threads>>>(g,eps,out);
}
} // namespace arborflow::three
