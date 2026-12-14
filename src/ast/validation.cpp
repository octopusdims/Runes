#include <runes/ast/function.hpp>
#include "core/program_validation.hpp"
#include "statement_payloads.hpp"
#include <algorithm>
#include <unordered_set>

namespace runes::ast {
namespace detail {
std::expected<void, Error> validate_uniformity(const Function &);
}
using detail::Failure;
using detail::fail;
using detail::StatementPayloads;
namespace {
using Rules = runes::detail::ProgramRules<Function, Expression, Statement>;
constexpr bool is_collective(ExpressionKind kind) { return kind == ExpressionKind::subgroup_sum; }
std::expected<void, Error> validate_node(const Function &f, const Expression &node) {
    if (auto valid = Rules::validate_node_types(f, node); !valid) return valid;
    return Rules::validate_node_resources(f, node);
}
std::expected<void, Error> validate_statement(const Function &f, const Statement &s) {
    if (auto valid = Rules::validate_statement_types(f, s); !valid) return valid;
    return Rules::validate_statement_resources(f, s);
}
bool readable(ResourceAccess a) { return a != ResourceAccess::write; }
bool writable(ResourceAccess a) { return a != ResourceAccess::read; }
bool compatible(const Parameter &actual, const Parameter &formal) {
    return actual.kind == formal.kind && actual.element_type == formal.element_type &&
           (!readable(formal.access) || readable(actual.access)) &&
           (!writable(formal.access) || writable(actual.access));
}

class ScopeValidator {
    const Function &function;
    const StatementPayloads &sites;
    std::vector<bool> available, declared;
    std::vector<std::uint64_t> visited;
    std::uint64_t epoch{0};
    void visit(ExprId id) {
        if (id == invalid_expr) {
            return;
        }
        if (id >= available.size()) {
            fail("recorded statement references an invalid node");
        }
        if (visited[id] == epoch) {
            return;
        }
        visited[id] = epoch;
        const auto &n = function.node(id);
        if (n.kind == ExpressionKind::local || is_collective(n.kind) || n.kind == ExpressionKind::atomic_fetch_add ||
            n.kind == ExpressionKind::trace_closest || n.kind == ExpressionKind::trace_occluded) {
            if (!available[id]) {
                fail("recorded value is used before its declaration or outside its scope", n.location);
            }
            return;
        }
        for (auto operand : n.operands) {
            visit(operand);
        }
    }
    void use(ExprId id) {
        ++epoch;
        visit(id);
    }
    void declare(ExprId id) {
        if (id == invalid_expr || id >= declared.size()) {
            fail("recorded declaration has an invalid node");
        }
        if (declared[id]) {
            fail("recorded local has multiple declarations", function.node(id).location);
        }
        declared[id] = available[id] = true;
    }
    void block(BlockId id) {
        std::vector<ExprId> locals;
        const auto &statements = function.block(id).statements;
        for (std::size_t i = 0; i < statements.size(); ++i) {
            const auto &s = statements[i];
            const auto site = sites.at(id, i);
            if (s.kind == StatementKind::tile) {
                const auto &operation = function.tiles.nodes.at(s.index);
                use(operation.scalar);
                use(operation.base);
                continue;
            }
            if (const auto *call = site.call) {
                for (const auto &argument : call->arguments) {
                    if (argument.mode != PassingMode::resource) {
                        use(argument.node);
                    }
                }
                for (auto result : call->results) {
                    declare(result);
                    locals.push_back(result);
                }
                continue;
            }
            if (const auto *result = site.returned) {
                for (auto value : result->values) {
                    use(value);
                }
                continue;
            }
            if (s.kind == StatementKind::declare_local) {
                use(s.operands[1]);
                declare(s.operands[0]);
                locals.push_back(s.operands[0]);
                continue;
            }
            if (s.kind == StatementKind::for_) {
                use(s.operands[1]);
                declare(s.operands[0]);
                use(s.operands[2]);
                use(s.operands[3]);
                block(s.body);
                available[s.operands[0]] = false;
                continue;
            }
            if (s.kind == StatementKind::expression && s.operands[0] != invalid_expr &&
                s.operands[0] < function.nodes.size() &&
                (is_collective(function.node(s.operands[0]).kind) ||
                 function.node(s.operands[0]).kind == ExpressionKind::atomic_fetch_add ||
                 function.node(s.operands[0]).kind == ExpressionKind::trace_closest ||
                 function.node(s.operands[0]).kind == ExpressionKind::trace_occluded)) {
                for (auto operand : function.node(s.operands[0]).operands) {
                    use(operand);
                }
                declare(s.operands[0]);
                locals.push_back(s.operands[0]);
                continue;
            }
            for (auto operand : s.operands) {
                use(operand);
            }
            if (s.body != invalid_block) {
                block(s.body);
            }
            if (s.else_body != invalid_block) {
                block(s.else_body);
            }
        }
        for (auto local : locals) {
            available[local] = false;
        }
    }

  public:
    ScopeValidator(const Function &f, const StatementPayloads &index)
        : function{f}, sites{index}, available(f.nodes.size()), declared(f.nodes.size()), visited(f.nodes.size()) {}
    void run(std::span<const ExprId> collective_nodes) {
        for (const auto &p : function.formals) {
            if (p.mode != PassingMode::resource) {
                declare(p.node);
            }
        }
        block(function.entry_block);
        for (const auto id : collective_nodes)
            if (!declared[id])
                fail("collective result requires one anchored expression statement", function.node(id).location);
    }
};

class GraphValidator {
    std::array<const Function *, 65> visiting{};
    unsigned active_functions{};
    std::unordered_set<const Function *> visited;
    bool synchronization{};

    struct Flow {
        bool next{true}, returned{false}, broken{false}, continued{false};
    };
    Flow block_flow(const Function &f, const StatementPayloads &sites, BlockId id, std::vector<bool> &active,
                    unsigned loop_depth = 0) {
        if (id >= f.blocks.size() || active[id]) {
            fail("recorded block graph has an invalid reference or cycle");
        }
        active[id] = true;
        Flow complete;
        const auto &block = f.block(id);
        for (std::size_t i = 0; i < block.statements.size(); ++i) {
            const auto &s = block.statements[i];
            const bool loop =
                s.kind == StatementKind::for_ || s.kind == StatementKind::while_ || s.kind == StatementKind::loop;
            if (loop_depth == 0 && (s.kind == StatementKind::break_ || s.kind == StatementKind::continue_)) {
                fail("break/continue requires a loop in the current function", s.location,
                     ErrorCode::invalid_control_flow);
            }
            Flow body, otherwise, current;
            if (s.body != invalid_block) {
                body = block_flow(f, sites, s.body, active, loop_depth + loop);
            }
            if (s.else_body != invalid_block) {
                otherwise = block_flow(f, sites, s.else_body, active, loop_depth);
            }
            if (sites.at(id, i).returned || s.kind == StatementKind::return_) {
                current = {false, true};
            } else if (s.kind == StatementKind::break_) {
                current = {false, false, true};
            } else if (s.kind == StatementKind::continue_) {
                current = {false, false, false, true};
            } else if (s.kind == StatementKind::if_) {
                current = {body.next || otherwise.next, body.returned || otherwise.returned,
                           body.broken || otherwise.broken, body.continued || otherwise.continued};
            } else if (s.kind == StatementKind::for_ || s.kind == StatementKind::while_ ||
                       s.kind == StatementKind::loop) {
                current = {s.kind != StatementKind::loop || body.broken, body.returned};
            }
            if (complete.next) {
                complete.returned |= current.returned;
                complete.broken |= current.broken;
                complete.continued |= current.continued;
                complete.next = current.next;
            }
        }
        active[id] = false;
        return complete;
    }

    void validate_body(const Function &f) {
        if (f.blocks.empty() || f.entry_block >= f.blocks.size()) {
            fail("recorded function has no valid body");
        }
        const auto &body = f;
        if (auto valid = Rules::validate_resource_metadata(body); !valid) {
            throw Failure{valid.error()};
        }
        StatementPayloads sites{f};
        std::vector<unsigned> call_uses(f.calls.size()), return_uses(f.returns.size());
        for (std::size_t i = 0; i < body.blocks.size(); ++i) {
            if (body.blocks[i].id != i) {
                fail("recorded block ids are not contiguous");
            }
            for (std::size_t j = 0; j < body.blocks[i].statements.size(); ++j) {
                const auto &s = body.blocks[i].statements[j];
                if (s.kind == StatementKind::tile && s.index >= f.tiles.nodes.size())
                    fail("tile statement has an invalid operation", s.location);
                const auto site = sites.at(static_cast<BlockId>(i), j);
                if (site.call || site.returned) {
                    if (s.body != invalid_block || s.else_body != invalid_block ||
                        std::any_of(s.operands.begin(), s.operands.end(), [](auto id) { return id != invalid_expr; }))
                        fail("call/return statement has unexpected operands or child blocks", s.location);
                    auto &uses = site.call ? call_uses : return_uses;
                    if (++uses[s.index] != 1) fail("call/return payload is used more than once", s.location);
                }
                for (auto operand : s.operands) {
                    if (operand != invalid_expr && operand >= body.nodes.size()) {
                        fail("recorded statement references an invalid node", s.location);
                    }
                }
                if (!site.call && !site.returned && s.kind != StatementKind::tile) {
                    if (auto valid = validate_statement(body, s); !valid) {
                        throw Failure{valid.error()};
                    }
                }
                if (f.callable && s.kind == StatementKind::return_) {
                    fail("Callable return does not belong to its recorded return domain", s.location);
                }
                if (s.kind == StatementKind::expression && s.operands[0] == invalid_expr && !site.call &&
                    !site.returned) {
                    fail("recorded expression has no operand or call/return anchor", s.location);
                }
            }
        }
        if (std::find(call_uses.begin(), call_uses.end(), 0u) != call_uses.end() ||
            std::find(return_uses.begin(), return_uses.end(), 0u) != return_uses.end())
            fail("call/return payload has no statement");
        if (f.block_size && (f.callable || f.entry != EntryKind::compute || !valid_block_size(*f.block_size, f.dimensions)))
            fail("invalid kernel block size");
        if (auto valid = tile::validate(f); !valid) throw Failure{valid.error()};
        for (const auto &block : body.blocks)
            for (const auto &statement : block.statements)
                synchronization |= statement.kind == StatementKind::barrier ||
                                   statement.kind == StatementKind::tile_dot ||
                                   (statement.kind == StatementKind::tile && f.tiles.nodes[statement.index].collective);
        std::vector<ExprId> collective_nodes;
        for (std::size_t i = 0; i < body.nodes.size(); ++i) {
            if (body.nodes[i].id != i) {
                fail("recorded node ids are not contiguous");
            }
            for (auto operand : body.nodes[i].operands) {
                if (operand != invalid_expr && operand >= body.nodes.size()) {
                    fail("recorded node references an invalid operand", body.nodes[i].location);
                }
            }
            if (auto valid = validate_node(body, body.nodes[i]); !valid) {
                throw Failure{valid.error()};
            }
            if (is_collective(body.nodes[i].kind)) {
                synchronization = true;
                collective_nodes.push_back(body.nodes[i].id);
            }
        }
        std::vector<std::uint8_t> marks(body.nodes.size());
        const auto node_graph = [&](auto &&self, ExprId id) -> void {
            if (id == invalid_expr || marks[id] == 2) {
                return;
            }
            if (marks[id] == 1) {
                fail("recorded expression graph contains a cycle", body.node(id).location);
            }
            marks[id] = 1;
            for (auto operand : body.node(id).operands) {
                self(self, operand);
            }
            marks[id] = 2;
        };
        for (const auto &node : body.nodes) {
            node_graph(node_graph, node.id);
        }
        std::vector<bool> formal_nodes(f.formals.empty() ? 0 : body.nodes.size());
        std::vector<bool> resource_parameters(body.parameters.size());
        std::size_t resource_count{};
        for (const auto &formal : f.formals) {
            if (!f.callable) {
                fail("entry functions cannot have Callable formals");
            }
            if (formal.mode == PassingMode::resource) {
                if (formal.resource_parameter >= body.parameters.size() ||
                    body.parameters[formal.resource_parameter].kind == ParameterKind::value ||
                    resource_parameters[formal.resource_parameter]) {
                    fail("Callable resource formal is invalid or duplicated");
                }
                resource_parameters[formal.resource_parameter] = true;
                ++resource_count;
            } else {
                if (formal.node >= body.nodes.size() || body.node(formal.node).kind != ExpressionKind::local ||
                    body.node(formal.node).type != formal.type || formal_nodes[formal.node])
                    fail("Callable value/reference formal is invalid or duplicated");
                formal_nodes[formal.node] = true;
            }
        }
        for (const auto &formal : f.formals)
            if (formal.mode == PassingMode::reference && body.node(formal.node).immutable)
                fail("Callable reference formal cannot be an immutable definition");
        for (const auto &capture : f.captures) {
            if (capture.parameter_index >= body.parameters.size()) {
                fail("capture slot has no parameter");
            }
            const auto &p = body.parameters[capture.parameter_index];
            if (p.kind == ParameterKind::value || p.kind != capture.descriptor.kind ||
                p.element_type != capture.descriptor.element_type || p.texture_count != capture.descriptor.texture_count ||
                p.access != capture.descriptor.access || resource_parameters[capture.parameter_index]) {
                fail("recorded capture descriptor disagrees with its parameter");
            }
            resource_parameters[capture.parameter_index] = true;
            ++resource_count;
        }
        for (const auto &block : body.blocks)
            for (const auto &statement : block.statements) {
                if (statement.dispatch_selector == invalid_expr) continue;
                if (statement.dispatch_selector >= body.nodes.size() ||
                    body.node(statement.dispatch_selector).type != type_of<std::uint32_t>())
                    fail("dispatch candidate has an invalid selector");
                if (statement.kind != StatementKind::if_ || statement.body == invalid_block ||
                    statement.else_body == invalid_block || statement.operands[0] == invalid_expr)
                    fail("dispatch candidate must retain its body and default");
                const auto &test = body.node(statement.operands[0]);
                if (test.kind != ExpressionKind::binary || test.binary != BinaryOp::equal ||
                    test.operands[0] != statement.dispatch_selector || test.operands[1] == invalid_expr)
                    fail("dispatch candidate test was modified");
                const auto &tag = body.node(test.operands[1]);
                if (tag.kind != ExpressionKind::constant || tag.type != type_of<std::uint32_t>() ||
                    tag.immediate[0] != statement.dispatch_tag)
                    fail("dispatch candidate tag disagrees with its test");
            }
        if (f.callable && resource_count != body.parameters.size()) {
            fail("Callable has a resource parameter with no formal or capture");
        }
        for (const auto &r : f.returns) {
            if (!f.callable || r.values.size() != f.return_types.size()) {
                fail("Callable return shape does not match its signature", r.location, ErrorCode::type_mismatch);
            }
            for (std::size_t i = 0; i < r.values.size(); ++i) {
                if (r.values[i] >= body.nodes.size() || body.node(r.values[i]).type != f.return_types[i]) {
                    fail("Callable return type does not match its signature", r.location, ErrorCode::type_mismatch);
                }
            }
        }
        for (const auto &c : f.calls) {
            if (!c.callee || !c.callee->callable) fail("call target is not a Callable", c.location);
        }
        std::vector<bool> active(body.blocks.size());
        const auto flow = block_flow(f, sites, body.entry_block, active);
        if (flow.broken || flow.continued) {
            fail("break/continue cannot cross a Callable boundary", {}, ErrorCode::invalid_control_flow);
        }
        if (f.callable && !f.return_types.empty() && flow.next) {
            fail("non-void Callable has a path with no return value");
        }
        ScopeValidator{f, sites}.run(collective_nodes);
    }
    void validate_call(const Function &f, const Call &c) {
        const auto &body = f;
        if (c.arguments.size() != c.callee->formals.size() || c.results.size() != c.callee->return_types.size()) {
            fail("Callable argument/result count does not match its signature", c.location, ErrorCode::type_mismatch);
        }
        for (std::size_t i = 0; i < c.arguments.size(); ++i) {
            const auto &a = c.arguments[i];
            const auto &p = c.callee->formals[i];
            if (a.mode != p.mode) {
                fail("Callable argument passing mode mismatch", c.location);
            }
            if (p.mode == PassingMode::resource) {
                if (a.resource_parameter >= body.parameters.size() ||
                    !compatible(body.parameters[a.resource_parameter], c.callee->parameters[p.resource_parameter])) {
                    fail("Callable resource argument violates its access/type contract", c.location,
                         ErrorCode::invalid_binding);
                }
            } else if (a.node >= body.nodes.size() || body.node(a.node).type != p.type ||
                       (p.mode == PassingMode::reference && !Rules::local_reference(body, a.node))) {
                fail("Callable value/reference argument has the wrong type", c.location, ErrorCode::type_mismatch);
            }
        }
        if (c.capture_parameters.size() != c.callee->captures.size())
            fail("Callable capture layout does not match its signature", c.location, ErrorCode::invalid_binding);
        for (std::size_t i = 0; i < c.capture_parameters.size(); ++i) {
            auto parameter = c.capture_parameters[i];
            if (parameter >= f.parameters.size() ||
                !compatible(f.parameters[parameter], c.callee->captures[i].descriptor))
                fail("Callable capture violates its access/type contract", c.location, ErrorCode::invalid_binding);
        }
        for (std::size_t i = 0; i < c.results.size(); ++i) {
            if (c.results[i] >= body.nodes.size() || body.node(c.results[i]).kind != ExpressionKind::local ||
                body.node(c.results[i]).type != c.callee->return_types[i]) {
                fail("Callable result local has the wrong type", c.location, ErrorCode::type_mismatch);
            }
        }
    }

  public:
    [[nodiscard]] bool has_synchronization() const noexcept { return synchronization; }
    void visit(const Function &f, unsigned depth = 0) {
        if (depth == 0 && f.calls.empty()) {
            validate_body(f);
            return;
        }
        if (visited.contains(&f)) return;
        const auto end = visiting.begin() + active_functions;
        if (depth > 64 || std::find(visiting.begin(), end, &f) != end)
            fail("recursive Callable graph or call depth greater than 64 is unsupported");
        visiting[active_functions++] = &f;
        // Body checking owns sizeable temporary state. Release that frame
        // before visiting child definitions, preserving the depth contract on
        // hosts whose default thread stack is only one MiB.
        validate_body(f);
        for (const auto &c : f.calls) {
            try {
                visit(*c.callee, depth + 1);
            } catch (Failure &e) {
                std::string frame = "call to " + c.callee->name;
                if (!c.location.file.empty()) {
                    frame += " at " + c.location.file + ':' + std::to_string(c.location.line) + ':' +
                             std::to_string(c.location.column);
                    // Keep a more specific callee location when one exists;
                    // location-less graph/depth errors belong to this edge.
                    if (e.error.location.file.empty()) e.error.location = c.location;
                }
                e.error.message = std::move(frame) + ": " + e.error.message;
                throw;
            }
            validate_call(f, c);
        }
        --active_functions;
        visited.insert(&f);
    }
};

} // namespace
std::expected<void, Error> validate(const Function &function) {
    if (function._publication.validated) return {};
    try {
        GraphValidator validator;
        validator.visit(function);
        if (!function.callable && validator.has_synchronization()) return detail::validate_uniformity(function);
        return {};
    } catch (const Failure &e) {
        return std::unexpected(e.error);
    } catch (const std::exception &e) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = e.what()});
    }
}

} // namespace runes::ast
