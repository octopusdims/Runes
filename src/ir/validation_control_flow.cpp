#include "validation_stages.hpp"
#include "uniformity.hpp"

#include <bit>
#include <functional>
#include <limits>
#include <optional>
#include <span>

namespace runes::ir::validation {

[[nodiscard]] std::expected<void, Error> validate_block(const Function &f, BlockId id, std::uint32_t loop_depth,
                                                        std::vector<bool> &active) {
    if (id >= f.blocks.size()) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_control_flow, .message = "statement references an invalid block"});
    }
    if (active[id]) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_control_flow, .message = "structured IR block graph contains a cycle"});
    }
    active[id] = true;
    for (const auto &stmt : f.block(id).statements) {
        for (auto operand : stmt.operands) {
            if (operand != invalid_node && operand >= f.nodes.size()) {
                active[id] = false;
                return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                             .message = "statement references an invalid node",
                                             .location = stmt.location});
            }
        }
        if (stmt.body != invalid_block && stmt.body >= f.blocks.size()) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                         .message = "statement references an invalid body block",
                                         .location = stmt.location});
        }
        if (stmt.else_body != invalid_block && stmt.else_body >= f.blocks.size()) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                         .message = "statement references an invalid else block",
                                         .location = stmt.location});
        }
        if (auto result = validate_statement_types(f, stmt); !result) {
            active[id] = false;
            return result;
        }
        if ((stmt.kind == StatementKind::if_ || stmt.kind == StatementKind::while_) &&
            (stmt.operands[0] == invalid_node || !f.node(stmt.operands[0]).type.is_bool() ||
             !f.node(stmt.operands[0]).type.is_scalar())) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                         .message = "control-flow condition must be bool",
                                         .location = stmt.location,
                                         .node_id = stmt.operands[0]});
        }
        if ((stmt.kind == StatementKind::break_ || stmt.kind == StatementKind::continue_) && loop_depth == 0u) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                         .message = "break/continue must be inside a device loop",
                                         .location = stmt.location});
        }
        if (stmt.kind == StatementKind::barrier && f.entry != EntryKind::compute) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "barriers are only valid in compute kernels",
                                         .location = stmt.location});
        }
        if ((stmt.kind == StatementKind::set_position || stmt.kind == StatementKind::set_varying) &&
            f.entry != EntryKind::vertex) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "vertex output used outside a vertex entry",
                                         .location = stmt.location});
        }
        if (stmt.kind == StatementKind::set_color && f.entry != EntryKind::fragment) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "fragment output used outside a fragment entry",
                                         .location = stmt.location});
        }
        if (stmt.kind == StatementKind::set_position && f.node(stmt.operands[0]).type != type_of<float4>()) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                         .message = "vertex position must be float4",
                                         .location = stmt.location,
                                         .node_id = stmt.operands[0]});
        }
        if (stmt.kind == StatementKind::set_color &&
            (stmt.index != 0u || f.node(stmt.operands[0]).type != type_of<float4>())) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                         .message = "v0.1 supports one float4 color attachment",
                                         .location = stmt.location,
                                         .node_id = stmt.operands[0]});
        }
        if (auto result = validate_statement_resources(f, stmt); !result) {
            active[id] = false;
            return result;
        }
        const auto nested_loop_depth =
            loop_depth +
            (stmt.kind == StatementKind::for_ || stmt.kind == StatementKind::while_ || stmt.kind == StatementKind::loop
                 ? 1u
                 : 0u);
        if (stmt.body != invalid_block) {
            if (auto result = validate_block(f, stmt.body, nested_loop_depth, active); !result) {
                active[id] = false;
                return result;
            }
        }
        if (stmt.else_body != invalid_block) {
            if (auto result = validate_block(f, stmt.else_body, loop_depth, active); !result) {
                active[id] = false;
                return result;
            }
        }
    }
    active[id] = false;
    return {};
}

// Type checking is not enough: a well-typed node may still refer to a value
// whose declaration is in another branch or has not executed yet.
class ScopeValidator {
    const Function &_function;
    std::vector<bool> _available, _declared;
    std::vector<std::uint64_t> _visited;
    std::uint64_t _epoch{0};

    std::expected<void, Error> fail(NodeId id, std::string message) const {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = std::move(message),
                                     .location = _function.node(id).location,
                                     .node_id = id});
    }
    std::expected<void, Error> visit(NodeId id) {
        if (id == invalid_node || _visited[id] == _epoch) {
            return {};
        }
        _visited[id] = _epoch;
        const auto &node = _function.node(id);
        if (node.kind == NodeKind::local || is_collective(node.kind) || node.kind == NodeKind::atomic_fetch_add ||
            node.kind == NodeKind::trace_closest || node.kind == NodeKind::trace_occluded) {
            if (!_available[id]) {
                return fail(id, "value is used before its declaration or outside its scope");
            }
            return {};
        }
        for (auto operand : node.operands) {
            if (auto result = visit(operand); !result) {
                return result;
            }
        }
        return {};
    }
    std::expected<void, Error> use(NodeId id) {
        ++_epoch;
        return visit(id);
    }
    std::expected<void, Error> declare(NodeId id) {
        if (_declared[id]) {
            return fail(id, "value has multiple declarations");
        }
        _declared[id] = _available[id] = true;
        return {};
    }
    std::expected<void, Error> block(BlockId id) {
        std::vector<NodeId> declarations;
        for (const auto &statement : _function.block(id).statements) {
            const auto &operands = statement.operands;
            if (statement.kind == StatementKind::declare_local) {
                if (auto result = use(operands[1]); !result) {
                    return result;
                }
                if (auto result = declare(operands[0]); !result) {
                    return result;
                }
                declarations.push_back(operands[0]);
                continue;
            }
            if (statement.kind == StatementKind::expression &&
                (is_collective(_function.node(operands[0]).kind) ||
                 _function.node(operands[0]).kind == NodeKind::atomic_fetch_add ||
                 _function.node(operands[0]).kind == NodeKind::trace_closest ||
                 _function.node(operands[0]).kind == NodeKind::trace_occluded)) {
                for (auto operand : _function.node(operands[0]).operands) {
                    if (auto result = use(operand); !result) {
                        return result;
                    }
                }
                if (auto result = declare(operands[0]); !result) {
                    return result;
                }
                declarations.push_back(operands[0]);
                continue;
            }
            if (statement.kind == StatementKind::for_) {
                if (auto result = use(operands[1]); !result) {
                    return result;
                }
                if (auto result = declare(operands[0]); !result) {
                    return result;
                }
                if (auto result = use(operands[2]); !result) {
                    return result;
                }
                if (auto result = use(operands[3]); !result) {
                    return result;
                }
                if (auto result = block(statement.body); !result) {
                    return result;
                }
                _available[operands[0]] = false;
                continue;
            }
            for (auto operand : operands) {
                if (auto result = use(operand); !result) {
                    return result;
                }
            }
            if (statement.body != invalid_block) {
                if (auto result = block(statement.body); !result) {
                    return result;
                }
            }
            if (statement.else_body != invalid_block) {
                if (auto result = block(statement.else_body); !result) {
                    return result;
                }
            }
        }
        for (auto local : declarations) {
            _available[local] = false;
        }
        return {};
    }

  public:
    explicit ScopeValidator(const Function &function)
        : _function{function}, _available(function.nodes.size()), _declared(function.nodes.size()),
          _visited(function.nodes.size()) {}
    std::expected<void, Error> run(std::span<const NodeId> collective_nodes) {
        if (auto result = block(_function.entry_block); !result) return result;
        for (const auto id : collective_nodes)
            if (!_declared[id]) return fail(id, "collective result requires one anchored expression statement");
        return {};
    }
};

std::expected<void, Error> validate_node_graph(const Function &function) {
    std::vector<std::uint8_t> marks(function.nodes.size());
    std::function<std::expected<void, Error>(NodeId)> visit = [&](NodeId id) -> std::expected<void, Error> {
        if (id == invalid_node || marks[id] == 2) {
            return {};
        }
        if (marks[id] == 1) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "IR expression graph contains a cycle",
                                         .location = function.node(id).location,
                                         .node_id = id});
        }
        marks[id] = 1;
        for (auto operand : function.node(id).operands) {
            if (auto result = visit(operand); !result) {
                return result;
            }
        }
        marks[id] = 2;
        return {};
    };
    for (const auto &node : function.nodes) {
        if (auto result = visit(node.id); !result) {
            return result;
        }
    }
    return {};
}

std::expected<void, Error> validate_scope(const Function &f, std::span<const NodeId> collectives) {
    return ScopeValidator{f}.run(collectives);
}

} // namespace runes::ir::validation
