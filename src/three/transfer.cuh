#pragma once
#include "basis.cuh"

namespace arborflow::three {
struct Sources { int begin,end; };
struct Pressure;
// Transfer the latest predictor and stage difference, four slots apart.
void transferHistory(Grid old,Grid next,const Sources* map,const Pressure* src,Pressure* dst);
void mapSources(Grid old, Grid next, Sources* map);
template<class T>
void transfer(Grid old, Grid next, const Sources* map, const Vec<T>* src, Vec<T>* dst);
// Restore the old weak divergence on the new pressure space. Add
// exactly the same base correction to an optional explicit stage.
template<class T>
void matchDivergence(Grid old,Grid next,const Sources* map,const Vec<T>* u,Vec<T>* raw,Vec<T>* trial);
} // namespace arborflow::three
