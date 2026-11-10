#include "validation_stages.hpp"
#include "uniformity.hpp"
#include "core/program_uniformity.hpp"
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
using runes::detail::UniformityControl;
using Flow = runes::detail::UniformityFlow;
using State = runes::detail::UniformityState;

class UniformityValidator {
    friend UniformityControl;
    const Function &_function;
    State _memo;
    std::vector<std::uint64_t> _visited;
    std::uint64_t _epoch{0};
    std::vector<std::int8_t> _barriers;

    static NodeId place(NodeId id) { return id; }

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
            uniform = values[id] != 0;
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
    std::expected<Flow, Error> block(BlockId id, State input, bool converged, bool loop_has_barrier) {
        Flow result{.values = std::move(input), .converged = converged};
        if (id == invalid_block) return result;
        for (const auto &statement : _function.block(id).statements) {
            if (!result.falls_through) break;
            switch (statement.kind) {
            case StatementKind::declare_local:
            case StatementKind::assign_local:
                result.values[statement.operands[0]] =
                    static_cast<std::uint8_t>(result.converged && uniform(statement.operands[1], result.values));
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
    explicit UniformityValidator(const Function &function)
        : _function{function}, _memo(function.nodes.size()), _visited(function.nodes.size()),
          _barriers(function.blocks.size(), -1) {}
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
