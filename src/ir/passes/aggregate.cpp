#include <runes/ir/passes/aggregate.hpp>
#include "core/program_aggregate.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <unordered_map>

namespace runes::ir {
namespace {

using runes::detail::leaves;
using FunctionLowering = runes::detail::AggregateLowering<Function, Node, Statement>;

} // namespace

bool has_aggregate_values(const Function &source) noexcept {
    return std::any_of(source.nodes.begin(), source.nodes.end(),
                       [](const auto &n) { return n.type.is_aggregate() || n.kind == NodeKind::aggregate_extract; }) ||
           std::any_of(source.private_allocations.begin(), source.private_allocations.end(),
                       [](const auto &a) { return a.element_type.is_aggregate(); });
}

std::shared_ptr<const Function> lower_aggregates(const std::shared_ptr<const Function> &source) {
    if (!has_aggregate_values(*source)) return source;
    return FunctionLowering{*source, true}.run();
}


} // namespace runes::ir
