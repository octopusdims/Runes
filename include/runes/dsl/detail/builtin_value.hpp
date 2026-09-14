#pragma once

#include <runes/dsl/var.hpp>

namespace runes::dsl {

struct BuiltinUInt3 {
    Var<std::uint32_t> x;
    Var<std::uint32_t> y;
    Var<std::uint32_t> z;
};

} // namespace runes::dsl
