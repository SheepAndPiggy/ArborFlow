#pragma once
#include "three/resolved/solver.cuh"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace channel_run {
using namespace arborflow::three;
using namespace arborflow::three::resolved;

struct Case {
    Layout grid{};
    double dt=.000125,re=182.088,cw=.5,initialCentre=18.;
    int steps=100,sample=10,report=100;
    const char* history=nullptr;
    const char* planes=nullptr;
    const char* checkpoint=nullptr;
    const char* restart=nullptr;
    int saveEvery=0;
};

inline void checkPaths(const Case& c) {
    namespace fs=std::filesystem;
    auto same=[](const char* a,const char* b) {
        return a && b && (fs::weakly_canonical(a)==fs::weakly_canonical(b) ||
               (fs::exists(a) && fs::exists(b) && fs::equivalent(a,b)));
    };
    if(same(c.history,c.planes))throw std::invalid_argument("history and planes need separate files");
    for(auto f:{c.history,c.planes}) {
        if(same(f,c.checkpoint) || same(f,c.restart))throw std::invalid_argument("output overlaps checkpoint");
        if(f && c.restart && fs::exists(f))throw std::invalid_argument("restart needs fresh output files");
    }
    if(c.checkpoint && fs::exists(c.checkpoint) && !same(c.checkpoint,c.restart))
        throw std::invalid_argument("use a new checkpoint path or resume this checkpoint");
    if(c.saveEvery<0 || (c.saveEvery && (!c.checkpoint || c.saveEvery%c.report)))
        throw std::invalid_argument("checkpoint interval must span whole report windows");
}

// Fixed-channel FP64 only. Each integer fits exactly in a word. The stamp
// includes the sampling cadence so window endpoints stay comparable.
using Word=std::uint64_t;
using Stamp=std::array<Word,16>;
inline Stamp stamp(const Case& c,int step) {
    const auto& l=c.grid;
    auto bits=[](double x){return std::bit_cast<Word>(x);};
    // Keep the original quadratic tag. A restart must preserve its basis.
    return {0x41464348414e0001ULL+Word(l.cubicNormal),Word(step),Word(l.nx),Word(l.nz),Word(l.core),Word(l.band),
            Word(l.pieces),bits(l.ratio),bits(l.lx),bits(l.lz),bits(c.dt),bits(c.re),bits(c.cw),
            bits(c.initialCentre),Word(c.sample),Word(c.report)};
}

// A streaming FNV-1a check for accidental file corruption. Only file I/O
// touches host buffers. At most one small slice of the state is staged.
inline Word checksum(Word h,const void* p,std::size_t bytes) {
    auto data=static_cast<const unsigned char*>(p);
    for(std::size_t i=0;i<bytes;i++)h=(h^data[i])*1099511628211ULL;
    return h;
}

using File=std::unique_ptr<FILE,decltype(&std::fclose)>;
constexpr Word offsetBasis=14695981039346656037ULL;
static_assert(sizeof(Point)==3*sizeof(double));

inline void save(const Case& c,const Solver<double>& flow) {
    auto path=std::string(c.checkpoint)+"."+std::to_string(getpid())+".tmp";
    File f(std::fopen(path.c_str(),"wb+x"),std::fclose);
    if(!f)throw std::runtime_error("cannot create temporary checkpoint");
    auto write=[&](const void* p,std::size_t bytes){
        if(std::fwrite(p,1,bytes,f.get())!=bytes)throw std::runtime_error("checkpoint write failed");
    };
    auto meta=stamp(c,flow.step());
    write(meta.data(),sizeof(meta));
    Word hash=checksum(offsetBasis,meta.data(),sizeof(meta));
    std::size_t count=nodes*c.grid.count();
    std::vector<Point> buf(std::min<std::size_t>(count,65536));
    for(std::size_t i=0;i<count;i+=buf.size()) {
        auto bytes=std::min(count-i,buf.size())*sizeof(Point);
        gpu::check(cudaMemcpy(buf.data(),flow.velocity()+i,bytes,cudaMemcpyDeviceToHost),"save velocity");
        hash=checksum(hash,buf.data(),bytes);
        write(buf.data(),bytes);
    }
    write(&hash,sizeof(hash));
    if(std::fflush(f.get()) || fsync(fileno(f.get())) || std::fseek(f.get(),0,SEEK_SET))
        throw std::runtime_error("checkpoint flush failed");
    // Always verify the closed window before publishing the new file.
    Word checked=offsetBasis,recorded=0;
    std::size_t left=sizeof(meta)+count*sizeof(Point);
    while(left) {
        auto n=std::min(left,buf.size()*sizeof(Point));
        if(std::fread(buf.data(),1,n,f.get())!=n)throw std::runtime_error("checkpoint readback failed");
        checked=checksum(checked,buf.data(),n);
        left-=n;
    }
    if(std::fread(&recorded,1,sizeof(recorded),f.get())!=sizeof(recorded) ||
       checked!=hash || recorded!=hash || std::fclose(f.release()))
        throw std::runtime_error("invalid temporary checkpoint");
    std::filesystem::rename(path,c.checkpoint);
}

inline int load(const Case& c,gpu::DeviceArray<Point>& seed) {
    File f(std::fopen(c.restart,"rb"),std::fclose);
    if(!f)throw std::runtime_error("cannot open checkpoint");
    auto read=[&](void* p,std::size_t bytes) {
        if(std::fread(p,1,bytes,f.get())!=bytes)throw std::runtime_error("incomplete checkpoint");
    };
    Stamp meta;
    read(meta.data(),sizeof(meta));
    if(!meta[1] || meta[1]>=Word(c.steps) || meta[1]%c.report || meta!=stamp(c,int(meta[1])))
        throw std::runtime_error("incompatible checkpoint or target step");
    Word hash=checksum(offsetBasis,meta.data(),sizeof(meta));
    std::vector<Point> buf(std::min<std::size_t>(seed.size(),65536));
    for(std::size_t i=0;i<seed.size();i+=buf.size()) {
        auto bytes=std::min(seed.size()-i,buf.size())*sizeof(Point);
        read(buf.data(),bytes);
        hash=checksum(hash,buf.data(),bytes);
        gpu::check(cudaMemcpy(seed.data()+i,buf.data(),bytes,cudaMemcpyHostToDevice),"load velocity");
    }
    Word recorded;
    read(&recorded,sizeof(recorded));
    if(hash!=recorded || std::fgetc(f.get())!=EOF || std::ferror(f.get()))
        throw std::runtime_error("invalid checkpoint checksum or size");
    return int(meta[1]);
}
} // namespace channel_run
