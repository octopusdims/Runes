#include "aggregate.hpp"
#include "core/program_aggregate.hpp"
#include <unordered_map>

namespace runes::ast::detail {
namespace {
using runes::detail::leaves;
class GraphLowering {
    std::unordered_map<const ast::Function *, std::shared_ptr<const ast::Function>> memo;

  public:
    std::shared_ptr<const ast::Function> run(const std::shared_ptr<const ast::Function> &source) {
        if (const auto found = memo.find(source.get()); found != memo.end()) return found->second;
        const auto has_aggregates =
            std::any_of(source->nodes.begin(), source->nodes.end(),
                        [](const auto &node) {
                            return node.type.is_aggregate() || node.kind == ast::ExpressionKind::aggregate_extract;
                        }) ||
            std::any_of(source->private_allocations.begin(), source->private_allocations.end(),
                        [](const auto &a) { return a.element_type.is_aggregate(); });
        bool changed = has_aggregates;
        std::vector<std::shared_ptr<const ast::Function>> callees;
        for (const auto &call : source->calls) {
            callees.push_back(run(call.callee));
            changed |= callees.back() != call.callee;
        }
        if (!changed) {
            memo.emplace(source.get(), source);
            return source;
        }
        auto result = std::make_shared<ast::Function>(*source);
        memo.emplace(source.get(), result);
        for (std::size_t i = 0; i < result->calls.size(); ++i) result->calls[i].callee = std::move(callees[i]);
        if (!has_aggregates) return result;
        runes::detail::AggregateLowering<ast::Function, ast::Expression, ast::Statement> lowering{*source};
        auto lowered = lowering.run();
        lowered->calls = std::move(result->calls);
        result = std::move(lowered);
        memo[source.get()] = result;
        result->formals.clear();
        for (const auto &formal : source->formals) {
            if (formal.mode == ast::PassingMode::resource) {
                result->formals.push_back(formal);
                continue;
            }
            for (const auto node : lowering.map_node(formal.node))
                result->formals.push_back({formal.mode, result->node(node).type, node, 0});
        }
        result->return_types.clear();
        for (const auto type : source->return_types)
            for (const auto &leaf : leaves(type)) result->return_types.push_back(leaf.type);
        for (auto &call : result->calls) {
            std::vector<ast::CallArgument> arguments;
            for (const auto &argument : call.arguments) {
                if (argument.mode == ast::PassingMode::resource) {
                    arguments.push_back(argument);
                    continue;
                }
                for (const auto node : lowering.map_node(argument.node)) arguments.push_back({argument.mode, node, 0});
            }
            call.arguments = std::move(arguments);
            std::vector<ExprId> results;
            for (const auto node : call.results) {
                const auto &fields = lowering.map_node(node);
                results.insert(results.end(), fields.begin(), fields.end());
            }
            call.results = std::move(results);
        }
        for (auto &site : result->returns) {
            std::vector<ExprId> values;
            for (const auto value : site.values) {
                const auto &fields = lowering.map_node(value);
                values.insert(values.end(), fields.begin(), fields.end());
            }
            site.values = std::move(values);
        }
        return result;
    }
};
} // namespace
std::shared_ptr<const ast::Function> lower_aggregates(const std::shared_ptr<const ast::Function> &source) {
    return GraphLowering{}.run(source);
}
} // namespace runes::ast::detail

namespace runes::ast::detail {
ExprId compose_aggregate(Type type, std::span<const ExprId> values, const std::function<ExprId(Expression)> &append) {
    std::size_t index = 0;
    const auto compose = [&](auto &&self, Type type) -> ExprId {
        if (!type.is_aggregate()) {
            if (index >= values.size()) throw std::invalid_argument{"aggregate is missing a value"};
            return values[index++];
        }
        auto result = append(Expression{.kind = ExpressionKind::constant, .type = type});
        for (std::size_t i = 0; i < type.aggregate->member_count(); ++i) {
            const auto field = self(self, type_from_layout(type.aggregate->member_type(i)));
            result = append(Expression{.kind = ExpressionKind::aggregate_insert,
                                       .type = type,
                                       .operands = {result, field, invalid_expr, invalid_expr},
                                       .index = static_cast<std::uint32_t>(i)});
        }
        return result;
    };
    const auto result = compose(compose, type);
    if (index != values.size()) throw std::invalid_argument{"aggregate has too many values"};
    return result;
}

} // namespace runes::ast::detail
