#pragma once
#include <cmath>
#include <stdexcept>
#include <iostream>

inline void require(bool ok, const char* message) {
    if(!ok) throw std::runtime_error(message);
}
inline void closeTo(double actual, double expected, double tol, const char* message) {
    if(!(std::abs(actual-expected)<=tol)) {
        std::cerr << message << " got " << actual << " expected " << expected << '\n';
        throw std::runtime_error(message);
    }
}
