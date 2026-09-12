#pragma once

#include <runes/ir.hpp>

namespace runes::ir::detail {

// Shared checks that do not depend on a compute/vertex/fragment entry stage.
[[nodiscard]] std::expected<void, Error> validate_recorded_resources(
    const Function &function);
// Type checks include the node/statement's resource kind, access and allocation
// bounds, evaluated against the recorded function's own parameter contracts.
[[nodiscard]] std::expected<void, Error> validate_recorded_node_types(
    const Function &function, const Node &node);
[[nodiscard]] std::expected<void, Error> validate_recorded_statement_types(
    const Function &function, const Statement &statement);

} // namespace runes::ir::detail
