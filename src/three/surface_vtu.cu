#include "surface_load.cuh"
#include <bit>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <vector>

namespace arborflow::three {
namespace {
template<class T>
void copy(T* out,const T* src,size_t count=1) {
    gpu::check(cudaMemcpy(out,src,count*sizeof(T),cudaMemcpyDeviceToHost),"copy surface snapshot");
}
}

// Keep MeshRefineCUDA's triangle numbering and geometry arrays. Its
// geometry-only writer does not carry arbitrary stresses or tangents.
// All quantities are evaluated on device. Host work is serialization.
template<class T>
void writeSurfaceSnapshot(const char* path,FacetMesh mesh,size_t vertices,SurfaceView<T> loads,
                          const Frame* frame,double time,double dt,double shift) {
    static_assert(std::endian::native==std::endian::little);
    constexpr bool dual=std::is_same_v<T,Dual>;
    std::vector<Tangent> xyz(vertices);
    std::vector<mesh::Triangle> triangles(mesh.count);
    std::vector<FacetLoad<T>> fields(mesh.count);
    SurfaceLoad<T> total;
    Frame motion;
    T reference;
    copy(xyz.data(),mesh.vertices,vertices);
    copy(triangles.data(),mesh.triangles,mesh.count);
    copy(fields.data(),loads.facets,mesh.count);
    copy(&total,loads.total);
    copy(&motion,frame);
    copy(&reference,loads.pressureReference);

    std::ofstream out;
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.open(path,std::ios::binary);
    out<<std::setprecision(17)<<"<?xml version=\"1.0\"?>\n"
       <<"<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
       <<"<UnstructuredGrid>\n<FieldData>\n";
    auto info=[&](const std::string& name,std::initializer_list<double> v) {
        out<<"<DataArray type=\"Float64\" Name=\""<<name<<"\" NumberOfComponents=\""<<v.size()
           <<"\" NumberOfTuples=\"1\" format=\"ascii\">";
        for(double x:v) out<<x<<' ';
        out<<"</DataArray>\n";
    };
    auto vector=[&](const std::string& name,auto v) {
        info(name,{Dual(v.x).v,Dual(v.y).v,Dual(v.z).v});
        if constexpr(dual) info("d_"+name,{Dual(v.x).d,Dual(v.y).d,Dual(v.z).d});
    };
    info("length_scale",{1.});
    info("TimeValue",{time});
    info("step_size",{dt});
    if(mesh.membrane) info("bdim_wall_shift",{shift});
    info("surface_load_valid",{total.valid});
    info("surface_coverage",{total.coverage});
    info("p_wall_reference",{Dual(reference).v});
    if constexpr(dual) info("d_p_wall_reference",{reference.d});
    vector("moment_origin",motion.center);
    vector("pressure_force",total.pressureForce);
    vector("viscous_force",total.viscousForce);
    vector("surface_moment",total.moment);
    out<<"</FieldData>\n<Piece NumberOfPoints=\""<<vertices<<"\" NumberOfCells=\""<<mesh.count<<"\">\n";

    std::vector<char> data;
    auto block=[&](const std::string& name,const char* type,size_t rows,int width,auto get) {
        out<<"<DataArray type=\""<<type<<"\" Name=\""<<name<<"\" NumberOfComponents=\""<<width
           <<"\" format=\"appended\" offset=\""<<data.size()<<"\"/>\n";
        using Item=decltype(get(size_t{},0));
        std::uint64_t size=rows*width*sizeof(Item);
        size_t offset=data.size();
        data.resize(offset+sizeof(size)+size);
        std::memcpy(data.data()+offset,&size,sizeof(size));
        offset+=sizeof(size);
        for(size_t i=0;i<rows;i++) for(int j=0;j<width;j++) {
            Item x=get(i,j);
            std::memcpy(data.data()+offset,&x,sizeof(x));
            offset+=sizeof(x);
        }
    };
    out<<"<PointData>\n";
    if constexpr(dual)
        block("d_position","Float64",vertices,3,[&](size_t i,int j){return xyz[i][j].d;});
    out<<"</PointData>\n<CellData>\n";
    int n=mesh.count;
    block("region_ids","UInt32",n,1,[](size_t,int){return std::uint32_t(0);});
    block("source_face_ids","UInt64",n,1,[](size_t i,int){return std::uint64_t(i);});
    block("corner_normals","Float64",n,9,[&](size_t i,int j){return Dual(fields[i].normal[j%3]).v;});
    block("coverage","Float64",n,1,[&](size_t i,int){return fields[i].coverage;});
    auto field=[&](const std::string& name,int width,auto get) {
        block(name,"Float64",n,width,[&](size_t i,int j){return Dual(get(fields[i],j)).v;});
        if constexpr(dual)
            block("d_"+name,"Float64",n,width,[&](size_t i,int j){return get(fields[i],j).d;});
    };
    field("area",1,[](const auto& f,int){return f.area;});
    field("normal",3,[](const auto& f,int j){return f.normal[j];});
    field(mesh.membrane ? "pressure_jump" : "wall_pressure",1,[](const auto& f,int){return f.pressure;});
    field("viscous_traction",3,[](const auto& f,int j){return f.viscous[j];});
    field("facet_moment",3,[](const auto& f,int j){return f.moment[j];});
    out<<"</CellData>\n<Points>\n";
    block("Points","Float64",vertices,3,[&](size_t i,int j){return xyz[i][j].v;});
    out<<"</Points>\n<Cells>\n";
    block("connectivity","Int64",3*n,1,[&](size_t i,int){
        auto t=triangles[i/3];
        int j=i%3;
        return std::int64_t(j==0 ? t.v0 : j==1 ? t.v1 : t.v2);
    });
    block("offsets","Int64",n,1,[](size_t i,int){return std::int64_t(3*(i+1));});
    block("types","UInt8",n,1,[](size_t,int){return std::uint8_t(5);});
    out<<"</Cells>\n</Piece></UnstructuredGrid>\n<AppendedData encoding=\"raw\">\n_";
    out.write(data.data(),data.size());
    out<<"\n</AppendedData>\n</VTKFile>\n";
    out.close();
}
template void writeSurfaceSnapshot(const char*,FacetMesh,size_t,SurfaceView<double>,const Frame*,double,double,double);
template void writeSurfaceSnapshot(const char*,FacetMesh,size_t,SurfaceView<Dual>,const Frame*,double,double,double);
} // namespace arborflow::three
