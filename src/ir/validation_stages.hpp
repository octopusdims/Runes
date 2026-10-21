#pragma once

#include <runes/ir.hpp>
#include <span>

namespace runes::ir {
struct RecordedFunction;
}

namespace runes::ir::validation {

[[nodiscard]] constexpr bool valid_value_type(Type type) noexcept {
    if (type.is_void() || type.lanes == 0u || type.lanes > 4u || type.columns == 0u || type.columns > 4u) {
        return false;
    }
    if (type.columns == 1u) {
        return true;
    }
    return type.scalar == ScalarKind::f32 && type.lanes == type.columns && type.lanes >= 2u;
}

[[nodiscard]] constexpr bool is_scalar(Type type, ScalarKind scalar) noexcept {
    return type.scalar == scalar && type.is_scalar();
}

[[nodiscard]] constexpr bool is_vector(Type type, ScalarKind scalar, std::uint8_t lanes) noexcept {
    return type.scalar == scalar && type.columns == 1u && type.lanes == lanes;
}

std::expected<void, Error> validate_resource_metadata(const Function &);
std::expected<void, Error> validate_node_resources(const Function &, const Node &);
std::expected<void, Error> validate_statement_resources(const Function &, const Statement &);
std::expected<void, Error> validate_node_types(const Function &, const Node &);
std::expected<void, Error> validate_statement_types(const Function &, const Statement &);
std::expected<void, Error> validate_block(const Function &, BlockId, std::uint32_t, std::vector<bool> &);
std::expected<void, Error> validate_node_graph(const Function &);
std::expected<void, Error> validate_scope(const Function &, std::span<const NodeId>);
std::expected<void, Error> validate_uniformity(const Function &);
std::expected<void, Error> validate_uniformity(const RecordedFunction &);

} // namespace runes::ir::validation
