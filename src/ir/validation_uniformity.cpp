#include "validation_stages.hpp"
#include "uniformity.hpp"
#include <runes/ir/passes/aggregate.hpp>

#include <bit>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <unordered_map>

namespace runes::ir::detail {

// This runs on structurally validated entry IR. A value is uniform
// only when all active invocations in a threadgroup are proven to agree. Memory
// loads remain divergent even with a uniform address: aliasing and intervening
// writes are deliberately outside this analysis.
namespace {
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
    std::vector<NodeId> _aliases;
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
    bool visit(NodeId id, const State &values) {
        if (id == invalid_node) return true;
        if (_visited[id] == _epoch) return _memo[id] != 0;
        _visited[id] = _epoch;
        const auto &node = _function.node(id);
        bool uniform = false;
        switch (node.kind) {
        case NodeKind::constant:
        case NodeKind::uniform_read:
        case NodeKind::dispatch_size:
        case NodeKind::threadgroup_id:
        case NodeKind::threadgroup_size:
        case NodeKind::buffer_size:
        case NodeKind::texture_size:
            uniform = true;
            break;
        case NodeKind::local:
            uniform = values[_aliases[id]] != 0;
            break;
        case NodeKind::unary:
        case NodeKind::binary:
        case NodeKind::cast:
        case NodeKind::construct:
        case NodeKind::extract:
        case NodeKind::intrinsic:
        case NodeKind::bitcast:
            uniform = true;
            for (auto operand : node.operands) uniform &= visit(operand, values);
            break;
        default:
            break;
        }
        _memo[id] = static_cast<std::uint8_t>(uniform);
        return uniform;
    }
    bool uniform(NodeId id, const State &values) {
        // Nodes may depend on mutable locals, so expression memoization is valid
        // for one evaluation only, never across assignments or loop iterations.
        ++_epoch;
        return visit(id, values);
    }
    bool contains_barrier(BlockId id) {
        if (id == invalid_block) return false;
        if (_barriers[id] >= 0) return _barriers[id] != 0;
        bool found = false;
        const auto &statements = _function.block(id).statements;
        for (std::size_t i = 0; i < statements.size(); ++i) {
            const auto &statement = statements[i];
            found |= statement.kind == StatementKind::barrier || statement.kind == StatementKind::tile_dot ||
                     (statement.kind == StatementKind::expression && statement.operands[0] != invalid_node &&
                      is_collective(_function.node(statement.operands[0]).kind)) ||
                     contains_barrier(statement.body) || contains_barrier(statement.else_body);
        }
        _barriers[id] = static_cast<std::int8_t>(found);
        return found;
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
                body_input[_aliases[statement.operands[0]]] = static_cast<std::uint8_t>(body_converged);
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
            const auto &statement = statements[i];
            switch (statement.kind) {
            case StatementKind::declare_local:
            case StatementKind::assign_local:
                result.values[_aliases[statement.operands[0]]] =
                    static_cast<std::uint8_t>(result.converged && uniform(statement.operands[1], result.values));
                break;
            case StatementKind::expression:
                if (is_collective(_function.node(statement.operands[0]).kind) && !result.converged)
                    return fail(statement, "subgroup collective requires provably workgroup-uniform control flow");
                break;
            case StatementKind::barrier:
                if (!result.converged) {
                    return fail(statement, "threadgroup barrier requires provably uniform control flow");
                }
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
    explicit UniformityValidator(const Function &function)
        : _function{function}, _memo(function.nodes.size()), _visited(function.nodes.size()),
          _barriers(function.blocks.size(), -1) {
        _aliases.reserve(function.nodes.size());
        for (const auto &node : function.nodes) _aliases.push_back(node.id);
    }
    std::expected<void, Error> run() {
        auto result = block(_function.entry_block, State(_function.nodes.size()), true, false);
        if (!result) return std::unexpected(result.error());
        return {};
    }
};
} // namespace

std::expected<void, Error> validate_uniformity(const Function &f) {
    if (!has_aggregate_values(f)) return UniformityValidator{f}.run();
    // Type/scope validation has already completed. Reuse the common field
    // lowering so uniformity and reference aliases are tracked per leaf,
    // including a uniform field next to a lane-dependent field.
    const auto source = std::shared_ptr<const Function>{&f, [](const Function *) {}};
    return UniformityValidator{*lower_aggregates(source)}.run();
}

} // namespace runes::ir::detail
