#pragma once
#include "basis.cuh"

namespace diffibm::three {
struct Sources { int begin,end; };
struct Pressure;
// Transfer the latest predictor and stage difference, four slots apart.
void transferHistory(Grid old,Grid next,const Sources* map,const Pressure* src,Pressure* dst);
void mapSources(Grid old, Grid next, Sources* map);
template<class T>
void transfer(Grid old, Grid next, const Sources* map, const Vec<T>* src, Vec<T>* dst);
} // namespace diffibm::three
