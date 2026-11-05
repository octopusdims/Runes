#pragma once
#include <runes/ast/function.hpp>
#include <functional>
namespace runes::ast::detail {
[[nodiscard]] std::shared_ptr<const Function> lower_aggregates(const std::shared_ptr<const Function> &);
[[nodiscard]] NodeId compose_aggregate(Type, std::span<const NodeId>, const std::function<NodeId(Node)> &);
} // namespace runes::ast::detail
