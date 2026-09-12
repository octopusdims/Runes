#pragma once

#include <cstdint>
#include <source_location>

#include <runes/dsl/var.hpp>

namespace runes::dsl {

struct BuiltinUInt3 {
    Var<std::uint32_t> x;
    Var<std::uint32_t> y;
    Var<std::uint32_t> z;
};

[[nodiscard]] BuiltinUInt3 dispatch_id(
    const std::source_location &where = std::source_location::current());
[[nodiscard]] BuiltinUInt3 dispatch_size(
    const std::source_location &where = std::source_location::current());
[[nodiscard]] BuiltinUInt3 thread_id(
    const std::source_location &where = std::source_location::current());
[[nodiscard]] BuiltinUInt3 threadgroup_id(
    const std::source_location &where = std::source_location::current());
[[nodiscard]] BuiltinUInt3 threadgroup_size(
    const std::source_location &where = std::source_location::current());


} // namespace runes::dsl
