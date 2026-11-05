#pragma once
#include <runes/ast/function.hpp>
#include <functional>
namespace runes::ast::detail {
[[nodiscard]] std::shared_ptr<const Function> lower_aggregates(const std::shared_ptr<const Function> &);
[[nodiscard]] ExprId compose_aggregate(Type, std::span<const ExprId>, const std::function<ExprId(Expression)> &);
} // namespace runes::ast::detail
