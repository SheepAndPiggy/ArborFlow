#pragma once
#include "basis.cuh"

namespace diffibm::three {
struct Sources { int begin,end; };
void mapSources(Grid old, Grid next, Sources* map);
template<class T>
void transfer(Grid old, Grid next, const Sources* map, const Vec<T>* src, Vec<T>* dst);
} // namespace diffibm::three
