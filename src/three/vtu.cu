#include "vtu.cuh"
#include "ibm.cuh"
#include <bit>
#include <fstream>
#include <iomanip>
#include <vector>

namespace arborflow::three {
namespace {
enum Field {
    Position,Velocity,Projected,MassFlux,ModifiedPressure,Eddy,Vorticity,QCriterion,
    Fluid,SheetWeight,SheetWeightDerivative,Distance,Shear,Foot,Valid,VelocityTangent,PressureTangent,MaskTangent,ShearTangent,
    WallP,WallPDerivative,WallGradient,WallPValid,
    Recovered,RecoveredTangent,WallYPlus,SpacingPlus,InwardMu,Level,Cut,Connectivity,Offsets,Types
};
struct Array {
    Field id;
    const char* name;
    const char* type="Float64";
    int components=1;
    size_t stride() const {
        if(id==Level || id==Cut || id==Types) return 1;
        if(id==Connectivity || id==Offsets) return 4;
        return components*sizeof(double);
    }
    int count(int cells) const {
        return id<Level || id==Connectivity ? cells*nodes : cells;
    }
};

__device__ double pressure(const Pressure& p,int k) {
    double a=0;
    for(int m=0;m<8;m++) {
        double t=p.v[m];
        for(int i=0;i<3;i++) if(m&(1<<i)) t*=rt3*(coordinate(k,i)-1);
        a+=t;
    }
    return a;
}
template<class T>
__global__ void pack(Snapshot<T> s,Field field,int begin,int n,double* data) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int k=begin+i;
    auto* byte=reinterpret_cast<std::uint8_t*>(data);
    auto* integer=reinterpret_cast<std::int32_t*>(data);
    if(field==Level) { byte[i]=s.grid.levels[k]; return; }
    if(field==Cut) { byte[i]=s.grid.flags[k]&1; return; }
    if(field==Types) { byte[i]=29; return; } // VTK_TRIQUADRATIC_HEXAHEDRON
    if(field==Offsets) { integer[i]=27*(k+1); return; }
    int c=k/27,j=k%27;
    if(field==Connectivity) {
        constexpr int order[]={0,2,8,6,18,20,26,24,1,5,7,3,19,23,25,21,9,11,17,15,12,14,10,16,4,22,13};
        integer[i]=27*c+order[j];
        return;
    }
    Point v{};
    switch(field) {
    case Position: v=s.grid.cells[c].node(j); break;
    case Velocity: v=value(s.velocity[k]); break;
    case Projected: v=value(s.projected[k]); break;
    case MassFlux: v=value(s.flux[k]); break;
    case VelocityTangent: v=tangent(s.velocity[k]); break;
    case ModifiedPressure: data[i]=pressure(s.pressure[c],j)/s.dt; return;
    case PressureTangent: data[i]=pressure(s.derivative[c],j)/s.dt; return;
    case Recovered: data[i]=value(s.reconstructed[k]); return;
    case RecoveredTangent: data[i]=tangent(s.reconstructed[k]); return;
    case Eddy: data[i]=value(s.stress[k].eddy); return;
    case Fluid: data[i]=value(s.wall[k].mu0); return;
    case SheetWeight: data[i]=value(s.sheetScale[k]); return;
    case SheetWeightDerivative: data[i]=tangent(s.sheetScale[k]); return;
    case Distance: data[i]=value(s.wall[k].distance); return;
    case MaskTangent: data[i]=tangent(s.wall[k].mu0); return;
    case Shear: v=value(s.samples[k].shear); break;
    case ShearTangent: v=tangent(s.samples[k].shear); break;
    case Foot: v=value(s.samples[k].foot); break;
    case Valid: data[i]=s.samples[k].valid; return;
    case WallP: data[i]=value(s.traces[k].pressure); return;
    case WallPDerivative: data[i]=tangent(s.traces[k].pressure); return;
    case WallGradient: data[i]=value(s.traces[k].normalGradient); return;
    case WallPValid: data[i]=s.traces[k].valid; return;
    case InwardMu: data[i]=inwardWeight(s.grid,s.wall,s.epsilon,k); return;
    case WallYPlus:
    case SpacingPlus: {
        // Unit density. Report only real fluid-side samples, never an
        // inferred stress for a blocked probe or a ghost-side distance.
        double d=value(s.wall[k].distance);
        if(!s.samples[k].valid || d<0) { data[i]=-1; return; }
        auto tau=value(s.samples[k].shear);
        double ut=sqrt(norm3d(tau.x,tau.y,tau.z));
        data[i]=(field==WallYPlus ? d+s.wallShift : .5*s.grid.cells[c].h)*ut/s.nu;
        return;
    }
    case Vorticity:
    case QCriterion: {
        // Cell-polynomial derivatives. Deliberately no jump lifting.
        Point grad[3]{};
        for(int a=0;a<3;a++) {
            int d=coordinate(j,a);
            for(int t=0;t<3;t++) {
                auto u=value(s.velocity[k+(t-d)*stride(a)]);
                grad[a]=grad[a]+u*(deriv(d,t)/s.grid.cells[c].h);
            }
        }
        if(field==QCriterion) {
            double trace=0;
            for(int a=0;a<3;a++) for(int b=0;b<3;b++) trace+=grad[a][b]*grad[b][a];
            data[i]=-0.5*trace;
            return;
        }
        v={grad[1].z-grad[2].y,grad[2].x-grad[0].z,grad[0].y-grad[1].x};
        break;
    }
    default: return;
    }
    for(int d=0;d<3;d++) data[3*i+d]=v[d];
}
}

template<class T>
void writeSnapshot(const char* path,Snapshot<T> s) {
    static_assert(std::endian::native==std::endian::little);
    std::ofstream file;
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file.open(path,std::ios::binary);
    int n=s.grid.count;
    file<<"<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" "
        <<"byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
        <<"<UnstructuredGrid>\n<FieldData>\n"<<std::setprecision(17);
    auto metadata=[&](const char* key,double value) {
        file<<"<DataArray type=\"Float64\" Name=\""<<key
            <<"\" NumberOfTuples=\"1\" format=\"ascii\">"<<value<<"</DataArray>\n";
    };
    metadata("TimeValue",s.time);
    metadata("kinematic_viscosity",s.nu);
    if(s.wall) {
        metadata("bdim_epsilon",s.epsilon);
        metadata("bdim_solid_mobility",s.solidMobility);
        metadata("bdim_probe_step",s.probeStep);
        metadata("bdim_probe_gap",s.probeGap);
        T reference;
        gpu::check(cudaMemcpy(&reference,s.reference,sizeof(T),cudaMemcpyDeviceToHost),"wall pressure reference");
        if constexpr(std::is_same_v<T,Dual>) {
            metadata("p_wall_reference",reference.v);
            metadata("d_p_wall_reference",reference.d);
        } else metadata("p_wall_reference",reference);
    }
    if(s.sheetHalfWidth>0) {
        metadata("bdim_sheet_halfwidth",s.sheetHalfWidth);
        metadata("bdim_wall_shift",s.wallShift);
    }
    file<<"</FieldData>\n<Piece NumberOfPoints=\""<<27*n<<"\" NumberOfCells=\""<<n<<"\">\n";
    std::vector<Array> arrays;
    std::uint64_t offset=0;
    auto add=[&](Array a) {
        arrays.push_back(a);
        file<<"<DataArray type=\""<<a.type<<"\" Name=\""<<a.name<<"\" NumberOfComponents=\""
            <<a.components<<"\" format=\"appended\" offset=\""<<offset<<"\"/>\n";
        offset+=sizeof(std::uint64_t)+a.stride()*a.count(n);
    };
    file<<"<PointData Vectors=\"velocity\">\n";
    add({Velocity,"velocity","Float64",3});
    add({Projected,"projected","Float64",3});
    add({MassFlux,"transport","Float64",3});
    add({ModifiedPressure,"p_modified"});
    add({Recovered,"p_modified_q2"});
    add({Eddy,"nu_sgs"});
    add({Vorticity,"vorticity","Float64",3});
    add({QCriterion,"Q"});
    if(s.wall) {
        add({Fluid,"mu0"});
        if(s.sheetScale) add({SheetWeight,"bdim_sheet_weight"});
        add({Distance,"band_distance"});
        add({InwardMu,"inward_mu0"});
        add({Shear,"wall_shear","Float64",3});
        add({Foot,"wall_foot","Float64",3});
        add({Valid,"shear_valid"});
        add({WallP,"p_wall_estimate"});
        add({WallGradient,"dp_dn_wall"});
        add({WallPValid,"p_wall_valid"});
        if(s.nu>0) {
            add({WallYPlus,"wall_y_plus"});
            add({SpacingPlus,"nodal_spacing_plus"});
        }
    }
    if(s.derivative) {
        add({VelocityTangent,"d_velocity","Float64",3});
        add({PressureTangent,"d_p_modified"});
        add({RecoveredTangent,"d_p_modified_q2"});
        if(s.wall) {
            add({MaskTangent,"d_mu0"});
            if(s.sheetScale) add({SheetWeightDerivative,"d_bdim_sheet_weight"});
            add({WallPDerivative,"d_p_wall_estimate"});
            add({ShearTangent,"d_wall_shear","Float64",3});
        }
    }
    file<<"</PointData>\n<CellData Scalars=\"level\">\n";
    add({Level,"level","UInt8"});
    add({Cut,"refinement_cut","UInt8"});
    file<<"</CellData>\n<Points>\n";
    add({Position,"Points","Float64",3});
    file<<"</Points>\n<Cells>\n";
    add({Connectivity,"connectivity","Int32"});
    add({Offsets,"offsets","Int32"});
    add({Types,"types","UInt8"});
    file<<"</Cells>\n</Piece></UnstructuredGrid>\n<AppendedData encoding=\"raw\">\n_";
    constexpr int chunk=65536;
    gpu::DeviceArray<double> device(3*chunk);
    std::vector<double> host(3*chunk);
    for(const auto& a:arrays) {
        std::uint64_t bytes=a.stride()*a.count(n);
        file.write(reinterpret_cast<const char*>(&bytes),sizeof(bytes));
        for(int first=0;first<a.count(n);first+=chunk) {
            int size=std::min(chunk,a.count(n)-first);
            pack<<<blocks(size),threads>>>(s,a.id,first,size,device.data());
            gpu::check(cudaGetLastError(),"pack Q2 VTU");
            auto length=a.stride()*size;
            gpu::check(cudaMemcpy(host.data(),device.data(),length,cudaMemcpyDeviceToHost),"copy VTU chunk");
            file.write(reinterpret_cast<const char*>(host.data()),length);
        }
    }
    file<<"\n</AppendedData>\n</VTKFile>\n";
    file.close();
}
template void writeSnapshot(const char*,Snapshot<double>);
template void writeSnapshot(const char*,Snapshot<Dual>);
} // namespace arborflow::three
