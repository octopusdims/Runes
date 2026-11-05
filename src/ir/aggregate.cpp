#include <runes/ir/aggregate.hpp>
#include "aggregate_lowering.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <unordered_map>

namespace runes::ir {
namespace {

using detail::leaves;
using FunctionLowering = detail::AggregateLowering<Function, Node, Statement>;

class GraphLowering {
    std::unordered_map<const RecordedFunction *, std::shared_ptr<const RecordedFunction>> memo;

  public:
    std::shared_ptr<const RecordedFunction> run(const std::shared_ptr<const RecordedFunction> &source) {
        if (const auto found = memo.find(source.get()); found != memo.end()) return found->second;
        const auto has_aggregates = has_aggregate_values(*source->body);
        bool changed = has_aggregates;
        std::vector<std::shared_ptr<const RecordedFunction>> callees;
        for (const auto &call : source->calls) {
            callees.push_back(run(call.callee));
            changed |= callees.back() != call.callee;
        }
        if (!changed) {
            memo.emplace(source.get(), source);
            return source;
        }
        auto result = std::make_shared<RecordedFunction>(*source);
        memo.emplace(source.get(), result);
        for (std::size_t i = 0; i < result->calls.size(); ++i) result->calls[i].callee = std::move(callees[i]);
        if (!has_aggregates) return result;
        FunctionLowering lowering{*source->body};
        result->body = lowering.run();
        result->formals.clear();
        for (const auto &formal : source->formals) {
            if (formal.mode == PassingMode::resource) {
                result->formals.push_back(formal);
                continue;
            }
            for (const auto node : lowering.map_node(formal.node))
                result->formals.push_back({formal.mode, result->body->node(node).type, node, 0});
        }
        result->return_types.clear();
        for (const auto type : source->return_types)
            for (const auto &leaf : leaves(type)) result->return_types.push_back(leaf.type);
        for (auto &call : result->calls) {
            call.statement = lowering.anchor(call.block, call.statement);
            std::vector<CallArgument> arguments;
            for (const auto &argument : call.arguments) {
                if (argument.mode == PassingMode::resource) {
                    arguments.push_back(argument);
                    continue;
                }
                for (const auto node : lowering.map_node(argument.node)) arguments.push_back({argument.mode, node, 0});
            }
            call.arguments = std::move(arguments);
            std::vector<NodeId> results;
            for (const auto node : call.results) {
                const auto &fields = lowering.map_node(node);
                results.insert(results.end(), fields.begin(), fields.end());
            }
            call.results = std::move(results);
        }
        for (auto &site : result->returns) {
            site.statement = lowering.anchor(site.block, site.statement);
            std::vector<NodeId> values;
            for (const auto value : site.values) {
                const auto &fields = lowering.map_node(value);
                values.insert(values.end(), fields.begin(), fields.end());
            }
            site.values = std::move(values);
        }
        for (auto &site : result->dispatch_cases) {
            site.statement = lowering.anchor(site.block, site.statement);
            site.selector = lowering.map_node(site.selector).front();
        }
        return result;
    }
};
} // namespace

bool has_aggregate_values(const Function &source) noexcept {
    return std::any_of(source.nodes.begin(), source.nodes.end(),
                       [](const auto &n) { return n.type.is_aggregate() || n.kind == NodeKind::aggregate_extract; }) ||
           std::any_of(source.private_allocations.begin(), source.private_allocations.end(),
                       [](const auto &a) { return a.element_type.is_aggregate(); });
}

std::shared_ptr<const RecordedFunction> lower_aggregates(const std::shared_ptr<const RecordedFunction> &source) {
    return GraphLowering{}.run(source);
}

std::shared_ptr<const Function> lower_aggregates(const std::shared_ptr<const Function> &source) {
    if (!has_aggregate_values(*source)) return source;
    return FunctionLowering{*source, true}.run();
}

NodeId compose_aggregate(Type type, std::span<const NodeId> values, const std::function<NodeId(Node)> &append) {
    std::size_t index = 0;
    const auto compose = [&](auto &&self, Type type) -> NodeId {
        if (!type.is_aggregate()) {
            if (index >= values.size()) throw std::invalid_argument{"aggregate is missing a value"};
            return values[index++];
        }
        auto result = append(Node{.kind = NodeKind::constant, .type = type});
        for (std::size_t i = 0; i < type.aggregate->member_count(); ++i) {
            const auto field = self(self, type_from_layout(type.aggregate->member_type(i)));
            result = append(Node{.kind = NodeKind::aggregate_insert,
                                 .type = type,
                                 .operands = {result, field, invalid_node, invalid_node},
                                 .index = static_cast<std::uint32_t>(i)});
        }
        return result;
    };
    const auto result = compose(compose, type);
    if (index != values.size()) throw std::invalid_argument{"aggregate has too many values"};
    return result;
}

} // namespace runes::ir
