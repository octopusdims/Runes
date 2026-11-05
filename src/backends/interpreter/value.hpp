#pragma once

#include <runes/ir.hpp>
#include <array>
#include <expected>
#include <utility>

namespace runes::interpreter::internal {

struct Value {
    runes::Type type{};
    std::array<std::uint32_t, 16> words{};
};

[[nodiscard]] inline Value zero(runes::Type type) { return Value{.type = type}; }
[[nodiscard]] inline bool as_bool(const Value &value) { return value.words[0] != 0u; }
[[nodiscard]] inline std::uint32_t as_u32(const Value &value) { return value.words[0]; }

[[nodiscard]] inline Error node_error(ErrorCode code, std::string message,
                               const ir::Node &node) {
    return Error{.code = code,
                 .message = std::move(message),
                 .location = node.location,
                 .node_id = node.id};
}

[[nodiscard]] std::expected<Value, Error> apply_binary(const ir::Node &, const Value &, const Value &);

} // namespace runes::interpreter::internal
