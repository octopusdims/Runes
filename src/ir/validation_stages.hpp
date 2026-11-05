#pragma once

#include <runes/ir.hpp>
#include "core/program_validation.hpp"
#include <span>
#include <limits>

namespace runes::ir {
struct RecordedFunction;
}

namespace runes::ir::validation {

[[nodiscard]] bool valid_layout(const DataLayout &layout, unsigned depth = 0) noexcept;

using ProgramRules = runes::detail::ProgramRules<Function, Node, Statement>;
[[nodiscard]] constexpr bool valid_value_type(Type type) noexcept { return ProgramRules::valid_value_type(type); }
[[nodiscard]] inline bool local_reference(const Function &f, NodeId id) { return ProgramRules::local_reference(f, id); }
[[nodiscard]] constexpr bool is_scalar(Type type, ScalarKind scalar) noexcept {
    return ProgramRules::is_scalar(type, scalar);
}
[[nodiscard]] constexpr bool is_vector(Type type, ScalarKind scalar, std::uint8_t lanes) noexcept {
    return ProgramRules::is_vector(type, scalar, lanes);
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
