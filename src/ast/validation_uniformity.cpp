#include <runes/ast/function.hpp>
#include <algorithm>
#include <numeric>
#include <optional>
#include <unordered_map>

namespace runes::ast::detail {

namespace {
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
    using State = std::vector<std::uint8_t>;
    struct Flow {
        State values;
        bool falls_through{true};
        bool converged{true};
        std::optional<State> breaks;
        std::optional<State> continues;
        bool divergent_break{false};
        bool divergent_continue{false};
        std::optional<State> returns;
        std::optional<State> return_values;
        bool divergent_return{false};
    };

    const Function &_function;
    const SynchronizationMap *_synchronization{};
    std::vector<std::size_t> _aliases, _offsets;
    State _memo;
    std::vector<std::uint64_t> _visited;
    std::uint64_t _epoch{0};
    std::vector<std::int8_t> _barriers;

    static void join(State &left, const State &right) {
        for (std::size_t i = 0; i < left.size(); ++i) left[i] &= right[i];
    }
    static void join(std::optional<State> &left, const State &right) {
        if (left)
            join(*left, right);
        else
            left = right;
    }
    static void merge_exits(Flow &into, const Flow &from) {
        if (from.breaks) join(into.breaks, *from.breaks);
        if (from.continues) join(into.continues, *from.continues);
        into.divergent_break |= from.divergent_break;
        into.divergent_continue |= from.divergent_continue;
        if (from.returns) join(into.returns, *from.returns);
        if (from.return_values) join(into.return_values, *from.return_values);
        into.divergent_return |= from.divergent_return;
    }
    static std::unexpected<Error> fail(const Statement &statement, std::string message) {
        return std::unexpected(
            Error{.code = ErrorCode::divergent_barrier, .message = std::move(message), .location = statement.location});
    }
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
        for (std::size_t i = 0; i < statements.size(); ++i) {
            const auto &statement = statements[i];
            if (const auto *call = call_at(id, i)) found |= _synchronization->at(call->callee.get());
            found |= statement.kind == StatementKind::barrier || statement.kind == StatementKind::tile_dot ||
                     (statement.kind == StatementKind::tile && _function.tiles.nodes[statement.index].collective) ||
                     (statement.kind == StatementKind::expression && statement.operands[0] != invalid_expr &&
                      (_function.node(statement.operands[0]).kind == ExpressionKind::subgroup_sum)) ||
                     contains_barrier(statement.body) || contains_barrier(statement.else_body);
        }
        _barriers[id] = static_cast<std::int8_t>(found);
        return found;
    }
    const Call *call_at(BlockId block, std::size_t index) const {
        const auto &statement = _function.block(block).statements[index];
        return statement.kind == StatementKind::call ? &_function.calls[statement.index] : nullptr;
    }
    const Return *return_at(BlockId block, std::size_t index) const {
        const auto &statement = _function.block(block).statements[index];
        return statement.kind == StatementKind::return_values ? &_function.returns[statement.index] : nullptr;
    }
    std::expected<void, Error> call(const Call &site, Flow &caller) {
        UniformityValidator callee{*site.callee, *_synchronization};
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
        if (result->falls_through) join(result->returns, result->values);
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
    std::expected<Flow, Error> loop(const Statement &statement, const State &input, bool converged) {
        const bool has_barrier = contains_barrier(statement.body);
        bool uniform_bounds = true;
        if (statement.kind == StatementKind::for_) {
            uniform_bounds = uniform(statement.operands[1], input) && uniform(statement.operands[3], input);
        }
        State header = input;
        bool divergent_iteration = false;
        for (;;) {
            auto body_input = header;
            bool body_converged = converged && !divergent_iteration;
            if (statement.kind == StatementKind::for_) {
                // DSL bounds are immutable snapshots. Raw IR may reference
                // a mutable local that native generators reload each iteration.
                body_converged &= uniform_bounds && uniform(statement.operands[2], header);
                body_input[place(statement.operands[0])] = static_cast<std::uint8_t>(body_converged);
            } else if (statement.kind == StatementKind::while_) {
                body_converged &= uniform(statement.operands[0], header);
            }
            auto body = block(statement.body, std::move(body_input), body_converged, has_barrier);
            if (!body) return std::unexpected(body.error());
            auto next_header = input;
            if (body->falls_through) join(next_header, body->values);
            if (body->continues) join(next_header, *body->continues);
            const bool next_divergent_iteration =
                divergent_iteration || body->divergent_break || body->divergent_continue || body->divergent_return;
            if (header == next_header && divergent_iteration == next_divergent_iteration) {
                Flow result{.values = std::move(next_header), .converged = converged};
                if (statement.kind == StatementKind::loop) {
                    // An unconditional loop has no zero-trip/condition exit.
                    result.falls_through = body->breaks.has_value();
                    if (body->breaks) result.values = std::move(*body->breaks);
                } else if (body->breaks) {
                    join(result.values, *body->breaks);
                }
                result.returns = std::move(body->returns);
                result.return_values = std::move(body->return_values);
                result.divergent_return = body->divergent_return;
                result.converged &= !body->divergent_return;
                return result;
            }
            // The two-point lattice only loses uniformity at loop headers.
            // Include continue edges, but keep break environments separate so
            // a later assignment cannot hide a divergent value on an exit.
            header = std::move(next_header);
            divergent_iteration = next_divergent_iteration;
        }
    }
    std::expected<Flow, Error> block(BlockId id, State input, bool converged, bool loop_has_barrier) {
        Flow result{.values = std::move(input), .converged = converged};
        if (id == invalid_block) return result;
        const auto &statements = _function.block(id).statements;
        for (std::size_t i = 0; i < statements.size(); ++i) {
            if (!result.falls_through) break;
            if (const auto *site = call_at(id, i)) {
                if (auto valid = call(*site, result); !valid) return std::unexpected(valid.error());
                continue;
            }
            if (const auto *site = return_at(id, i)) {
                State values;
                for (auto node : site->values)
                    for (std::size_t leaf = 0; leaf < leaf_count(_function.node(node).type); ++leaf)
                        values.push_back(result.converged && uniform(node, result.values, leaf));
                join(result.return_values, values);
                join(result.returns, result.values);
                result.divergent_return |= !result.converged;
                result.falls_through = false;
                continue;
            }
            const auto &statement = statements[i];
            switch (statement.kind) {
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
            case StatementKind::expression:
                if ((_function.node(statement.operands[0]).kind == ExpressionKind::subgroup_sum) && !result.converged)
                    return fail(statement, "subgroup collective requires provably workgroup-uniform control flow");
                break;
            case StatementKind::barrier:
                if (!result.converged) {
                    return fail(statement, "threadgroup barrier requires provably uniform control flow");
                }
                break;
            case StatementKind::tile:
                if (_function.tiles.nodes[statement.index].collective && !result.converged)
                    return fail(statement, "tile collective requires provably uniform control flow");
                break;
            case StatementKind::tile_dot: {
                if (!result.converged) return fail(statement, "tile dot requires provably uniform control flow");
                auto fallback = block(statement.body, result.values, result.converged, loop_has_barrier);
                if (!fallback) return std::unexpected(fallback.error());
                result.values = std::move(fallback->values);
                break;
            }
            case StatementKind::break_:
            case StatementKind::continue_: {
                const bool is_break = statement.kind == StatementKind::break_;
                if (loop_has_barrier && !result.converged) {
                    return fail(statement, is_break
                                               ? "divergent break may skip a synchronization or collective iteration"
                                               : "divergent continue may skip a synchronization or collective");
                }
                if (is_break) {
                    join(result.breaks, result.values);
                    result.divergent_break |= !result.converged;
                } else {
                    join(result.continues, result.values);
                    result.divergent_continue |= !result.converged;
                }
                result.falls_through = false;
                break;
            }
            case StatementKind::if_: {
                const bool arm_converged = result.converged && uniform(statement.operands[0], result.values);
                auto yes = block(statement.body, result.values, arm_converged, loop_has_barrier);
                if (!yes) return std::unexpected(yes.error());
                auto no = block(statement.else_body, result.values, arm_converged, loop_has_barrier);
                if (!no) return std::unexpected(no.error());
                if (yes->falls_through && no->falls_through) {
                    result.values = std::move(yes->values);
                    join(result.values, no->values);
                } else if (yes->falls_through) {
                    result.values = std::move(yes->values);
                } else if (no->falls_through) {
                    result.values = std::move(no->values);
                }
                result.falls_through = yes->falls_through || no->falls_through;
                // Structured branches reconverge at their merge only if
                // no subset of the group escaped through break/continue.
                result.converged &= !yes->divergent_break && !yes->divergent_continue && !no->divergent_break &&
                                    !no->divergent_continue && !yes->divergent_return && !no->divergent_return;
                merge_exits(result, *yes);
                merge_exits(result, *no);
                break;
            }
            case StatementKind::for_:
            case StatementKind::while_:
            case StatementKind::loop: {
                auto nested = loop(statement, result.values, result.converged);
                if (!nested) return std::unexpected(nested.error());
                result.values = std::move(nested->values);
                result.falls_through = nested->falls_through;
                result.converged = nested->converged;
                if (nested->returns) join(result.returns, *nested->returns);
                if (nested->return_values) join(result.return_values, *nested->return_values);
                result.divergent_return |= nested->divergent_return;
                // A loop consumes its own exits. Its merge restores the
                // surrounding control; lane-dependent values stay tainted.
                break;
            }
            default:
                break;
            }
        }
        return result;
    }

  public:
    UniformityValidator(const Function &function, const SynchronizationMap &synchronization)
        : _function{function}, _synchronization{&synchronization}, _barriers(function.blocks.size(), -1) {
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
                        return fail(statement,
                                    "early return is forbidden in kernels with barriers or subgroup collectives");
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
