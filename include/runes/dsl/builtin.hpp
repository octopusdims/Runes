#pragma once

#include <cstdint>
#include <source_location>

#include <runes/dsl/operators.hpp>

namespace runes::dsl {

struct BuiltinUInt3 {
    Value<std::uint32_t> x;
    Value<std::uint32_t> y;
    Value<std::uint32_t> z;
    [[nodiscard]] auto xy() const { return make_uint2(x, y); }
    [[nodiscard]] auto xyz() const { return make_uint3(x, y, z); }
};

[[nodiscard]] BuiltinUInt3 dispatch_id(const std::source_location &where = std::source_location::current());
[[nodiscard]] BuiltinUInt3 dispatch_size(const std::source_location &where = std::source_location::current());
[[nodiscard]] BuiltinUInt3 thread_id(const std::source_location &where = std::source_location::current());
[[nodiscard]] BuiltinUInt3 threadgroup_id(const std::source_location &where = std::source_location::current());
[[nodiscard]] BuiltinUInt3 threadgroup_size(const std::source_location &where = std::source_location::current());

} // namespace runes::dsl
