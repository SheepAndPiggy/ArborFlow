#include "operators.cuh"
#include "three/mortar.cuh"

namespace arborflow::three::resolved {
namespace {
// Constrain velocity, not just its RT1 transport. Only the normal
// component changes. A matching face has exactly one writer per pair.
template<class T>
__global__ void matching(Mesh m,Vec<T>* v) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=m.links.count*nodes)return;
    int c=k/nodes,l=k%nodes;
    for(int a=0;a<3;a++) if(coordinate(l,a)==2) {
        auto& f=m.links.face(c,2*a+1);
        if(f.piece!=-1) continue;
        int j=f.neighbor[0],p=j*nodes+l-2*stride(a);
        T avg;
        if(a==1) {
            double h=m.layer(c).h.y,d=m.layer(j).h.y;
            avg=(v[k][a]*h+v[p][a]*d)*(1./(h+d));
        } else avg=(v[k][a]+v[p][a])*.5;
        v[k][a]=avg;
        v[p][a]=avg;
    }
}

// Match the four Q1 normal moments in physical face mass. The
// subface complement may carry independent velocity fluctuations.
template<class T>
__global__ void hanging(Mesh m,Vec<T>* v) {
    int id=blockIdx.x,t=threadIdx.x;
    int key=m.links.mortars[id],c=key/6,f=key%6;
    auto& face=m.links.faces[key];
    double hc=m.layer(c).h.y,hf=m.layer(face.neighbor[0]).h.y;
    extern __shared__ double storage[];
    auto diff=reinterpret_cast<Trace<T>*>(storage);
    if(t==0) {
        auto a=plane(v,c,1,2*(f%2));
        a.add(normalTrace(m.links,v,c,1,f%2),-1.);
        *diff=a;
    }
    __syncthreads();
    if(t<36) {
        auto p=childTrace(*diff,t/9);
        auto& x=v[faceNode(face.neighbor[t/9],f^1,t%9)].y;
        x=x+p.eval(t%3-1.,t%9/3-1.)*(hc/(hf+hc));
    } else if(t<45) {
        auto& x=v[faceNode(c,f,t-36)].y;
        x=x-diff->eval(t%3-1.,(t-36)/3-1.)*(hf/(hf+hc));
    }
}
}
template<class T>
void conform(Mesh m,Vec<T>* v) {
    matching<<<blocks(m.links.count*nodes),threads>>>(m,v);
    hanging<<<m.links.mortarCount,64,sizeof(Trace<T>)>>>(m,v);
    gpu::check(cudaGetLastError(),"channel normal continuity");
}
template void conform(Mesh,Point*);
template void conform(Mesh,Tangent*);
} // namespace arborflow::three::resolved
