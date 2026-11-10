#include <runes/ast/function.hpp>
#include "core/program_uniformity.hpp"
#include <algorithm>
#include <numeric>
#include <optional>
#include <unordered_map>

namespace runes::ast::detail {

namespace {
using runes::detail::intersect_uniformity;
using runes::detail::UniformityControl;
using runes::detail::UniformityFlow;
using State = runes::detail::UniformityState;

using SynchronizationMap = std::unordered_map<const Function *, bool>;
bool recorded_synchronization(const Function &function, SynchronizationMap &known) {
    if (const auto found = known.find(&function); found != known.end()) return found->second;
    bool synchronization = std::any_of(function.nodes.begin(), function.nodes.end(),
                                       [](const auto &node) { return node.kind == ExpressionKind::subgroup_sum; });
    for (const auto &block : function.blocks)
        for (const auto &statement : block.statements)
            synchronization |=
                statement.kind == StatementKind::barrier || statement.kind == StatementKind::tile_dot ||
                (statement.kind == StatementKind::tile && function.tiles.nodes[statement.index].collective);
    for (const auto &call : function.calls) synchronization |= recorded_synchronization(*call.callee, known);
    known.emplace(&function, synchronization);
    return synchronization;
}

// This runs on structurally validated entry IR or its recorded call graph. A value is uniform
// only when all active invocations in a threadgroup are proven to agree. Memory
// loads remain divergent even with a uniform address: aliasing and intervening
// writes are deliberately outside this analysis.
class UniformityValidator {
    friend UniformityControl;
    struct Flow : UniformityFlow {
        std::optional<State> returns;
        std::optional<State> return_values;
        bool divergent_return{};

        bool diverged_on_return() const { return divergent_return; }
        void merge_returns(const Flow &from) {
            if (from.returns) intersect_uniformity(returns, *from.returns);
            if (from.return_values) intersect_uniformity(return_values, *from.return_values);
            divergent_return |= from.divergent_return;
        }
    };

    const Function &_function;
    const SynchronizationMap &_synchronization;
    std::vector<std::size_t> _aliases, _offsets;
    State _memo;
    std::vector<std::uint64_t> _visited;
    std::uint64_t _epoch{0};
    std::vector<std::int8_t> _barriers;

    static std::size_t leaf_count(Type type) {
        if (!type.is_aggregate()) return 1;
        std::size_t result = 0;
        for (std::size_t i = 0; i < type.aggregate->member_count(); ++i)
            result += leaf_count(type_from_layout(type.aggregate->member_type(i)));
        return result;
    }
    static std::size_t member_begin(Type type, std::size_t member) {
        std::size_t begin = 0;
        for (std::size_t i = 0; i < member; ++i) begin += leaf_count(type_from_layout(type.aggregate->member_type(i)));
        return begin;
    }
    std::size_t place(ExprId id, std::size_t leaf = 0) const {
        const auto &node = _function.node(id);
        if (node.kind == ExpressionKind::aggregate_extract)
            return place(node.operands[0], member_begin(_function.node(node.operands[0]).type, node.index) + leaf);
        return _aliases[_offsets[id] + leaf];
    }
    bool visit(ExprId id, std::size_t leaf, const State &values) {
        if (id == invalid_expr) return true;
        const auto slot = _offsets[id] + leaf;
        if (_visited[slot] == _epoch) return _memo[slot] != 0;
        _visited[slot] = _epoch;
        const auto &node = _function.node(id);
        bool uniform = false;
        switch (node.kind) {
        case ExpressionKind::constant:
        case ExpressionKind::uniform_read:
        case ExpressionKind::dispatch_size:
        case ExpressionKind::threadgroup_id:
        case ExpressionKind::threadgroup_size:
        case ExpressionKind::buffer_size:
        case ExpressionKind::texture_size:
            uniform = true;
            break;
        case ExpressionKind::local:
            uniform = values[place(id, leaf)] != 0;
            break;
        case ExpressionKind::aggregate_extract:
            uniform =
                visit(node.operands[0], member_begin(_function.node(node.operands[0]).type, node.index) + leaf, values);
            break;
        case ExpressionKind::aggregate_insert: {
            const auto begin = member_begin(node.type, node.index);
            const auto count = leaf_count(type_from_layout(node.type.aggregate->member_type(node.index)));
            uniform = leaf >= begin && leaf < begin + count ? visit(node.operands[1], leaf - begin, values)
                                                            : visit(node.operands[0], leaf, values);
            break;
        }
        case ExpressionKind::unary:
        case ExpressionKind::binary:
        case ExpressionKind::cast:
        case ExpressionKind::construct:
        case ExpressionKind::extract:
        case ExpressionKind::intrinsic:
        case ExpressionKind::bitcast:
            uniform = true;
            for (auto operand : node.operands)
                if (operand != invalid_expr)
                    for (std::size_t i = 0; i < leaf_count(_function.node(operand).type); ++i)
                        uniform &= visit(operand, i, values);
            break;
        default:
            break;
        }
        _memo[slot] = static_cast<std::uint8_t>(uniform);
        return uniform;
    }
    bool uniform(ExprId id, const State &values, std::size_t leaf = 0) {
        // Each evaluation gets its own epoch: mutable inputs may have changed.
        ++_epoch;
        return visit(id, leaf, values);
    }
    bool contains_barrier(BlockId id) {
        if (id == invalid_block) return false;
        if (_barriers[id] >= 0) return _barriers[id] != 0;
        bool found = false;
        const auto &statements = _function.block(id).statements;
        for (const auto &statement : statements) {
            if (statement.kind == StatementKind::call)
                found |= _synchronization.at(_function.calls[statement.index].callee.get());
            found |= statement.kind == StatementKind::barrier || statement.kind == StatementKind::tile_dot ||
                     (statement.kind == StatementKind::tile && _function.tiles.nodes[statement.index].collective) ||
                     (statement.kind == StatementKind::expression && statement.operands[0] != invalid_expr &&
                      _function.node(statement.operands[0]).kind == ExpressionKind::subgroup_sum) ||
                     contains_barrier(statement.body) || contains_barrier(statement.else_body);
        }
        _barriers[id] = static_cast<std::int8_t>(found);
        return found;
    }
    std::expected<void, Error> call(const Call &site, Flow &caller) {
        UniformityValidator callee{*site.callee, _synchronization};
        State input(callee._aliases.size());
        std::unordered_map<std::size_t, std::size_t> references;
        for (std::size_t i = 0; i < site.arguments.size(); ++i) {
            const auto &formal = site.callee->formals[i];
            const auto &actual = site.arguments[i];
            if (formal.mode == PassingMode::resource) continue;
            for (std::size_t leaf = 0; leaf < leaf_count(formal.type); ++leaf) {
                const auto slot = callee._offsets[formal.node] + leaf;
                if (formal.mode == PassingMode::reference)
                    callee._aliases[slot] = references.emplace(place(actual.node, leaf), slot).first->second;
                input[callee._aliases[slot]] = uniform(actual.node, caller.values, leaf);
            }
        }
        auto result = callee.block(callee._function.entry_block, std::move(input), caller.converged, false);
        if (!result) return std::unexpected(result.error());
        if (result->falls_through) intersect_uniformity(result->returns, result->values);
        if (result->returns)
            for (std::size_t i = 0; i < site.arguments.size(); ++i) {
                const auto &formal = site.callee->formals[i];
                if (formal.mode == PassingMode::reference)
                    for (std::size_t leaf = 0; leaf < leaf_count(formal.type); ++leaf)
                        caller.values[place(site.arguments[i].node, leaf)] =
                            (*result->returns)[callee.place(formal.node, leaf)];
            }
        std::size_t index = 0;
        for (auto node : site.results)
            for (std::size_t leaf = 0; leaf < leaf_count(_function.node(node).type); ++leaf)
                caller.values[place(node, leaf)] = result->return_values ? (*result->return_values)[index++] : 0;
        return {};
    }
    std::expected<Flow, Error> block(BlockId id, State input, bool converged, bool loop_has_barrier) {
        Flow result{{.values = std::move(input), .converged = converged}};
        if (id == invalid_block) return result;
        for (const auto &statement : _function.block(id).statements) {
            if (!result.falls_through) break;
            switch (statement.kind) {
            case StatementKind::call:
                if (auto valid = call(_function.calls[statement.index], result); !valid)
                    return std::unexpected(valid.error());
                break;
            case StatementKind::return_values: {
                State values;
                for (auto node : _function.returns[statement.index].values)
                    for (std::size_t leaf = 0; leaf < leaf_count(_function.node(node).type); ++leaf)
                        values.push_back(result.converged && uniform(node, result.values, leaf));
                intersect_uniformity(result.return_values, values);
                intersect_uniformity(result.returns, result.values);
                result.divergent_return |= !result.converged;
                result.falls_through = false;
                break;
            }
            case StatementKind::declare_local:
            case StatementKind::assign_local: {
                const auto target = statement.operands[0], value = statement.operands[1];
                State leaves(leaf_count(_function.node(target).type));
                for (std::size_t leaf = 0; leaf < leaves.size(); ++leaf)
                    leaves[leaf] = result.converged && uniform(value, result.values, leaf);
                for (std::size_t leaf = 0; leaf < leaves.size(); ++leaf)
                    result.values[place(target, leaf)] = leaves[leaf];
                break;
            }
            case StatementKind::tile:
                if (_function.tiles.nodes[statement.index].collective && !result.converged)
                    return UniformityControl::fail(statement, "tile collective requires provably uniform control flow");
                break;
            default:
                if (auto valid = UniformityControl::step(*this, statement, result, loop_has_barrier); !valid)
                    return std::unexpected(valid.error());
                break;
            }
        }
        return result;
    }

  public:
    UniformityValidator(const Function &function, const SynchronizationMap &synchronization)
        : _function{function}, _synchronization{synchronization}, _barriers(function.blocks.size(), -1) {
        std::size_t count = 0;
        _offsets.reserve(function.nodes.size());
        for (const auto &node : function.nodes) {
            _offsets.push_back(count);
            count += leaf_count(node.type);
        }
        _aliases.resize(count);
        std::iota(_aliases.begin(), _aliases.end(), std::size_t{});
        _memo.resize(count);
        _visited.resize(count);
    }
    std::expected<void, Error> run() {
        {
            if (!contains_barrier(_function.entry_block)) return {};
            for (const auto &body : _function.blocks)
                for (const auto &statement : body.statements)
                    if (statement.kind == StatementKind::return_)
                        return UniformityControl::fail(
                            statement, "early return is forbidden in kernels with barriers or subgroup collectives");
        }
        auto result = block(_function.entry_block, State(_aliases.size()), true, false);
        if (!result) return std::unexpected(result.error());
        return {};
    }
};

} // namespace

std::expected<void, Error> validate_uniformity(const Function &f) {
    SynchronizationMap synchronization;
    if (!recorded_synchronization(f, synchronization)) return {};
    return UniformityValidator{f, synchronization}.run();
}

} // namespace runes::ast::detail
