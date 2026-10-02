#pragma once

#include <runes/dsl/var.hpp>

namespace runes::dsl {

struct BuiltinUInt3 {
    Value<std::uint32_t> x;
    Value<std::uint32_t> y;
    Value<std::uint32_t> z;
};

} // namespace runes::dsl
