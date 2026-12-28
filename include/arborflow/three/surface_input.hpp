#pragma once
#include <StlReader.hpp>
#include <VtuReader.hpp>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace arborflow::three {
// File I/O only. Section compatibility, motion and measurements run on GPU.
struct SurfaceInput {
    mesh::Geometry wall;
    std::vector<double> mode;
};
inline SurfaceInput readSurface(const char* path,const char* displacement=nullptr) {
    if(!path) throw std::invalid_argument("missing surface file");
    auto ext=std::filesystem::path(path).extension();
    if(ext!=".stl" && ext!=".vtu") throw std::invalid_argument("expected .stl or .vtu");
    auto ref=ext==".stl" ? mesh::readStl(path) : mesh::readVtu(path);
    SurfaceInput input{std::move(ref.geometry),{}};
    if(displacement) {
        std::ifstream data(displacement);
        input.mode.resize(input.wall.positions.size());
        double x,z;
        for(auto& y:input.mode)
            if(!(data>>x>>y>>z) || x!=0 || z!=0)
                throw std::invalid_argument("expected one 0 dy 0 displacement per vertex");
        if(!(data>>std::ws).eof()) throw std::invalid_argument("extra bending-mode entries");
    }
    return input;
}
} // namespace arborflow::three
