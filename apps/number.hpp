#pragma once
#include <charconv>
#include <stdexcept>
#include <string_view>

namespace cli {
template<class T> T number(std::string_view text) {
    T v;
    auto end=text.data()+text.size();
    auto r=std::from_chars(text.data(),end,v);
    if(r.ec!=std::errc{} || r.ptr!=end) throw std::invalid_argument("invalid number");
    return v;
}
} // namespace cli
