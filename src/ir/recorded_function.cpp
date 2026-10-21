#include <runes/ir/recorded_function.hpp>
#include <runes/ir/collective.hpp>
#include "validation_detail.hpp"
#include "validation_stages.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <functional>
#include <sstream>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace runes::ir {
namespace {

struct Failure {
    Error error;
};
[[noreturn]] void fail(std::string message, SourceLocation location = {}, ErrorCode code = ErrorCode::invalid_program) {
    throw Failure{Error{.code = code, .message = std::move(message), .location = std::move(location)}};
}
using Anchor = std::pair<BlockId, std::size_t>;
bool at(const auto &site, BlockId block, std::size_t statement) {
    return site.block == block && site.statement == statement;
}
const ReturnSite *return_at(const RecordedFunction &f, BlockId b, std::size_t i) {
    auto it = std::find_if(f.returns.begin(), f.returns.end(), [&](auto &r) { return at(r, b, i); });
    return it == f.returns.end() ? nullptr : &*it;
}
const CallSite *call_at(const RecordedFunction &f, BlockId b, std::size_t i) {
    auto it = std::find_if(f.calls.begin(), f.calls.end(), [&](auto &c) { return at(c, b, i); });
    return it == f.calls.end() ? nullptr : &*it;
}
bool readable(Access a) { return a != Access::write; }
bool writable(Access a) { return a != Access::read; }
bool compatible(const Parameter &actual, const Parameter &formal) {
    return actual.kind == formal.kind && actual.element_type == formal.element_type &&
           (!readable(formal.access) || readable(actual.access)) &&
           (!writable(formal.access) || writable(actual.access));
}

class RecordedScopeValidator {
    const RecordedFunction &function;
    std::vector<bool> available, declared;
    std::vector<std::uint64_t> visited;
    std::uint64_t epoch{0};
    void visit(NodeId id) {
        if (id == invalid_node) {
            return;
        }
        if (id >= available.size()) {
            fail("recorded statement references an invalid node");
        }
        if (visited[id] == epoch) {
            return;
        }
        visited[id] = epoch;
        const auto &n = function.body->node(id);
        if (n.kind == NodeKind::local || is_collective(n.kind) || n.kind == NodeKind::atomic_fetch_add ||
            n.kind == NodeKind::trace_closest || n.kind == NodeKind::trace_occluded) {
            if (!available[id]) {
                fail("recorded value is used before its declaration or outside its scope", n.location);
            }
            return;
        }
        for (auto operand : n.operands) {
            visit(operand);
        }
    }
    void use(NodeId id) {
        ++epoch;
        visit(id);
    }
    void declare(NodeId id) {
        if (id == invalid_node || id >= declared.size()) {
            fail("recorded declaration has an invalid node");
        }
        if (declared[id]) {
            fail("recorded local has multiple declarations", function.body->node(id).location);
        }
        declared[id] = available[id] = true;
    }
    void block(BlockId id) {
        std::vector<NodeId> locals;
        const auto &statements = function.body->block(id).statements;
        for (std::size_t i = 0; i < statements.size(); ++i) {
            if (const auto *call = call_at(function, id, i)) {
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
            if (const auto *result = return_at(function, id, i)) {
                for (auto value : result->values) {
                    use(value);
                }
                continue;
            }
            const auto &s = statements[i];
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
            if (s.kind == StatementKind::expression && s.operands[0] != invalid_node &&
                s.operands[0] < function.body->nodes.size() &&
                (is_collective(function.body->node(s.operands[0]).kind) ||
                 function.body->node(s.operands[0]).kind == NodeKind::atomic_fetch_add ||
                 function.body->node(s.operands[0]).kind == NodeKind::trace_closest ||
                 function.body->node(s.operands[0]).kind == NodeKind::trace_occluded)) {
                for (auto operand : function.body->node(s.operands[0]).operands) {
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
    explicit RecordedScopeValidator(const RecordedFunction &f)
        : function{f}, available(f.body->nodes.size()), declared(f.body->nodes.size()), visited(f.body->nodes.size()) {}
    void run(std::span<const NodeId> collective_nodes) {
        for (const auto &p : function.formals) {
            if (p.mode != PassingMode::resource) {
                declare(p.node);
            }
        }
        block(function.body->entry_block);
        for (const auto id : collective_nodes)
            if (!declared[id])
                fail("collective result requires one anchored expression statement", function.body->node(id).location);
    }
};

class GraphValidator {
    std::unordered_set<const RecordedFunction *> visiting, visited;

    struct Flow {
        bool next{true}, returned{false}, broken{false}, continued{false};
    };
    Flow block_flow(const RecordedFunction &f, BlockId id, std::unordered_set<BlockId> &active,
                    unsigned loop_depth = 0) {
        if (id >= f.body->blocks.size() || !active.insert(id).second) {
            fail("recorded block graph has an invalid reference or cycle");
        }
        Flow complete;
        const auto &block = f.body->block(id);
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
                body = block_flow(f, s.body, active, loop_depth + loop);
            }
            if (s.else_body != invalid_block) {
                otherwise = block_flow(f, s.else_body, active, loop_depth);
            }
            if (return_at(f, id, i) || s.kind == StatementKind::return_) {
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
        active.erase(id);
        return complete;
    }

    void validate_body(const RecordedFunction &f) {
        if (!f.body || f.body->blocks.empty() || f.body->entry_block >= f.body->blocks.size()) {
            fail("recorded function has no valid body");
        }
        const auto &body = *f.body;
        if (auto valid = detail::validate_recorded_resources(body); !valid) {
            throw Failure{valid.error()};
        }
        for (std::size_t i = 0; i < body.blocks.size(); ++i) {
            if (body.blocks[i].id != i) {
                fail("recorded block ids are not contiguous");
            }
            for (std::size_t j = 0; j < body.blocks[i].statements.size(); ++j) {
                const auto &s = body.blocks[i].statements[j];
                for (auto operand : s.operands) {
                    if (operand != invalid_node && operand >= body.nodes.size()) {
                        fail("recorded statement references an invalid node", s.location);
                    }
                }
                if (!call_at(f, static_cast<BlockId>(i), j) && !return_at(f, static_cast<BlockId>(i), j)) {
                    if (auto valid = detail::validate_recorded_statement_types(body, s); !valid) {
                        throw Failure{valid.error()};
                    }
                }
                if (f.callable && s.kind == StatementKind::return_) {
                    fail("Callable return does not belong to its recorded return domain", s.location);
                }
                if (s.kind == StatementKind::expression && s.operands[0] == invalid_node &&
                    !call_at(f, static_cast<BlockId>(i), j) && !return_at(f, static_cast<BlockId>(i), j)) {
                    fail("recorded expression has no operand or call/return anchor", s.location);
                }
            }
        }
        std::vector<NodeId> collective_nodes;
        for (std::size_t i = 0; i < body.nodes.size(); ++i) {
            if (body.nodes[i].id != i) {
                fail("recorded node ids are not contiguous");
            }
            for (auto operand : body.nodes[i].operands) {
                if (operand != invalid_node && operand >= body.nodes.size()) {
                    fail("recorded node references an invalid operand", body.nodes[i].location);
                }
            }
            if (auto valid = detail::validate_recorded_node_types(body, body.nodes[i]); !valid) {
                throw Failure{valid.error()};
            }
            if (is_collective(body.nodes[i].kind)) {
                collective_nodes.push_back(body.nodes[i].id);
            }
        }
        std::vector<std::uint8_t> marks(body.nodes.size());
        std::function<void(NodeId)> node_graph = [&](NodeId id) {
            if (id == invalid_node || marks[id] == 2) {
                return;
            }
            if (marks[id] == 1) {
                fail("recorded expression graph contains a cycle", body.node(id).location);
            }
            marks[id] = 1;
            for (auto operand : body.node(id).operands) {
                node_graph(operand);
            }
            marks[id] = 2;
        };
        for (const auto &node : body.nodes) {
            node_graph(node.id);
        }
        std::vector<Anchor> anchors;
        const auto anchor = [&](BlockId block, std::size_t statement, SourceLocation location) {
            if (block >= body.blocks.size() || statement >= body.block(block).statements.size()) {
                fail("recorded call/return has an invalid statement anchor", location);
            }
            if (std::find(anchors.begin(), anchors.end(), Anchor{block, statement}) != anchors.end()) {
                fail("recorded call/return anchors overlap", location);
            }
            anchors.emplace_back(block, statement);
            const auto &s = body.block(block).statements[statement];
            if (s.kind != StatementKind::expression || s.operands[0] != invalid_node) {
                fail("recorded call/return anchor was modified", location);
            }
        };
        std::unordered_set<NodeId> formal_nodes;
        std::unordered_set<std::uint32_t> resource_parameters;
        for (const auto &formal : f.formals) {
            if (!f.callable) {
                fail("entry functions cannot have Callable formals");
            }
            if (formal.mode == PassingMode::resource) {
                if (formal.resource_parameter >= body.parameters.size() ||
                    !resource_parameters.insert(formal.resource_parameter).second) {
                    fail("Callable resource formal is invalid or duplicated");
                }
            } else if (formal.node >= body.nodes.size() || body.node(formal.node).kind != NodeKind::local ||
                       body.node(formal.node).type != formal.type || !formal_nodes.insert(formal.node).second) {
                fail("Callable value/reference formal is invalid or duplicated");
            }
        }
        for (const auto &formal : f.formals)
            if (formal.mode == PassingMode::reference && body.node(formal.node).immutable)
                fail("Callable reference formal cannot be an immutable definition");
        for (const auto &capture : f.captures) {
            if (!capture.resource || capture.parameter_index >= body.parameters.size()) {
                fail("recorded resource capture has no resource or parameter");
            }
            const auto &p = body.parameters[capture.parameter_index];
            if (p.kind != capture.descriptor.kind || p.element_type != capture.descriptor.element_type ||
                p.access != capture.descriptor.access || !resource_parameters.insert(capture.parameter_index).second) {
                fail("recorded capture descriptor disagrees with its parameter");
            }
        }
        std::unordered_set<const Statement *> dispatch_sites;
        for (const auto &candidate : f.dispatch_cases) {
            if (candidate.block >= body.blocks.size() ||
                candidate.statement >= body.block(candidate.block).statements.size() ||
                candidate.selector >= body.nodes.size() ||
                body.node(candidate.selector).type != type_of<std::uint32_t>())
                fail("recorded dispatch candidate has an invalid site or selector");
            const auto &statement = body.block(candidate.block).statements[candidate.statement];
            if (!dispatch_sites.insert(&statement).second) fail("recorded dispatch candidates overlap");
            if (statement.kind != StatementKind::if_ || statement.body == invalid_block ||
                statement.else_body == invalid_block || statement.operands[0] == invalid_node)
                fail("recorded dispatch candidate must retain its body and default");
            const auto &test = body.node(statement.operands[0]);
            if (test.kind != NodeKind::binary || test.binary != BinaryOp::equal ||
                test.operands[0] != candidate.selector || test.operands[1] == invalid_node)
                fail("recorded dispatch candidate test was modified");
            const auto &tag = body.node(test.operands[1]);
            if (tag.kind != NodeKind::constant || tag.type != type_of<std::uint32_t>() ||
                tag.immediate[0] != candidate.tag)
                fail("recorded dispatch candidate tag disagrees with its test");
        }
        if (f.callable && resource_parameters.size() != body.parameters.size()) {
            fail("Callable has a resource parameter with no formal or capture");
        }
        for (const auto &r : f.returns) {
            anchor(r.block, r.statement, r.location);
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
            anchor(c.block, c.statement, c.location);
            if (!c.callee || !c.callee->callable) fail("call target is not a Callable", c.location);
        }
        std::unordered_set<BlockId> active;
        const auto flow = block_flow(f, body.entry_block, active);
        if (flow.broken || flow.continued) {
            fail("break/continue cannot cross a Callable boundary", {}, ErrorCode::invalid_control_flow);
        }
        if (f.callable && !f.return_types.empty() && flow.next) {
            fail("non-void Callable has a path with no return value");
        }
        RecordedScopeValidator{f}.run(collective_nodes);
    }
    void validate_call(const RecordedFunction &f, const CallSite &c) {
        const auto &body = *f.body;
            if (c.arguments.size() != c.callee->formals.size() || c.results.size() != c.callee->return_types.size()) {
                fail("Callable argument/result count does not match its signature", c.location,
                     ErrorCode::type_mismatch);
            }
            for (std::size_t i = 0; i < c.arguments.size(); ++i) {
                const auto &a = c.arguments[i];
                const auto &p = c.callee->formals[i];
                if (a.mode != p.mode) {
                    fail("Callable argument passing mode mismatch", c.location);
                }
                if (p.mode == PassingMode::resource) {
                    if (a.resource_parameter >= body.parameters.size() ||
                        !compatible(body.parameters[a.resource_parameter],
                                    c.callee->body->parameters[p.resource_parameter])) {
                        fail("Callable resource argument violates its access/type contract", c.location,
                             ErrorCode::invalid_binding);
                    }
                } else if (a.node >= body.nodes.size() || body.node(a.node).type != p.type ||
                           (p.mode == PassingMode::reference &&
                             (body.node(a.node).kind != NodeKind::local || body.node(a.node).immutable))) {
                    fail("Callable value/reference argument has the wrong type", c.location, ErrorCode::type_mismatch);
                }
            }
            for (std::size_t i = 0; i < c.results.size(); ++i) {
                if (c.results[i] >= body.nodes.size() || body.node(c.results[i]).kind != NodeKind::local ||
                    body.node(c.results[i]).type != c.callee->return_types[i]) {
                    fail("Callable result local has the wrong type", c.location, ErrorCode::type_mismatch);
                }
            }
    }

  public:
    void visit(const RecordedFunction &f, unsigned depth = 0) {
        if (visited.contains(&f)) return;
        if (depth > 64 || !visiting.insert(&f).second)
            fail("recursive Callable graph or call depth greater than 64 is unsupported");
        // Body checking owns sizeable temporary state. Release that frame
        // before visiting child definitions, preserving the depth contract on
        // hosts whose default thread stack is only one MiB.
        validate_body(f);
        for (const auto &c : f.calls) {
            try {
                visit(*c.callee, depth + 1);
            } catch (Failure &e) {
                std::string frame = "call to " + (c.callee->body ? c.callee->body->name : "<invalid>");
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
        visiting.erase(&f);
        visited.insert(&f);
    }
};

class Inliner {
    std::shared_ptr<Function> output = std::make_shared<Function>();
    std::vector<CapturedResource> captures;
    std::size_t statement_count{0};
    PreparationDiagnostics diagnostics;
    EntryPreparationOptions options;
    struct ExpansionFrame {
        const RecordedFunction *source;
        SourceLocation site;
        std::size_t contribution;
    };
    std::vector<ExpansionFrame> chain;
    std::unordered_map<const RecordedFunction *, std::size_t> contribution_indices;
    void enter(const RecordedFunction &source, const SourceLocation &site) {
        auto [it, inserted] = contribution_indices.try_emplace(&source, diagnostics.expansion_sources.size());
        if (inserted)
            diagnostics.expansion_sources.push_back(
                {.function = source.body->name, .recorded_hash = stable_hash(*source.body), .call_site = site});
        ++diagnostics.expansion_sources[it->second].invocations;
        chain.push_back({&source, site, it->second});
    }
    [[noreturn]] void expansion_limit(const char *reason, SourceLocation location = {}) const {
        std::ostringstream out;
        out << reason << " (nodes=" << output->nodes.size() << ", statements=" << statement_count
            << ", private_allocations=" << output->private_allocations.size() << ")\nexpansion chain:";
        for (const auto &frame : chain) {
            out << "\n  " << frame.source->body->name;
            if (!frame.site.file.empty())
                out << " at " << frame.site.file << ':' << frame.site.line << ':' << frame.site.column;
        }
        if (!chain.empty() && !chain.back().site.file.empty()) location = chain.back().site;
        fail(out.str(), std::move(location));
    }
    struct Frame {
        const RecordedFunction &source;
        std::vector<NodeId> nodes;
        std::vector<std::uint32_t> parameters;
        std::uint32_t private_base, shared_base, tile_dot_base;
    };
    NodeId node(Node value) {
        if (output->nodes.size() >= 1'000'000) {
            expansion_limit("Callable expansion exceeded one million nodes", value.location);
        }
        if (!chain.empty()) ++diagnostics.expansion_sources[chain.back().contribution].nodes;
        value.id = static_cast<NodeId>(output->nodes.size());
        output->nodes.push_back(std::move(value));
        return output->nodes.back().id;
    }
    BlockId block() {
        auto id = static_cast<BlockId>(output->blocks.size());
        output->blocks.push_back({id, {}});
        return id;
    }
    void emit(BlockId b, Statement s) {
        if (++statement_count > 1'000'000) {
            expansion_limit("Callable expansion exceeded one million statements", s.location);
        }
        if (!chain.empty()) ++diagnostics.expansion_sources[chain.back().contribution].statements;
        output->block(b).statements.push_back(std::move(s));
    }
    NodeId constant(Type type, std::uint32_t word = 0) {
        return node(Node{.kind = NodeKind::constant, .type = type, .immediate = {word, word, word, word}});
    }
    NodeId zero(Type type) {
        if (!type.is_matrix()) {
            return constant(type);
        }
        auto column = constant(Type{type.scalar, type.lanes});
        return node(Node{.kind = NodeKind::construct,
                         .type = type,
                         .operands = {column, column, type.columns >= 3 ? column : invalid_node,
                                      type.columns >= 4 ? column : invalid_node},
                         .immediate = {type.columns, 0, 0, 0}});
    }
    NodeId local(BlockId b, Type type, NodeId value = invalid_node, SourceLocation location = {}) {
        auto n = node(Node{.kind = NodeKind::local, .type = type, .location = location});
        emit(b, Statement{.kind = StatementKind::declare_local,
                          .operands = {n, value, invalid_node, invalid_node},
                          .location = location});
        return n;
    }
    void assign(BlockId b, NodeId target, NodeId value, SourceLocation location = {}) {
        emit(b, Statement{.kind = StatementKind::assign_local,
                          .operands = {target, value, invalid_node, invalid_node},
                          .location = location});
    }
    NodeId mapped(const Frame &f, NodeId id) {
        if (id == invalid_node) {
            return id;
        }
        if (id >= f.nodes.size()) {
            fail("Callable expansion found an invalid node reference");
        }
        return f.nodes[id];
    }
    std::uint32_t capture(const CapturedResource &value) {
        for (auto &existing : captures) {
            if (existing.resource == value.resource && existing.descriptor.kind == value.descriptor.kind &&
                existing.descriptor.element_type == value.descriptor.element_type) {
                if (existing.device_id != value.device_id) {
                    fail("captured resource has inconsistent device identity");
                }
                if (existing.descriptor.access != value.descriptor.access) {
                    existing.descriptor.access = Access::read_write;
                    output->parameters[existing.parameter_index].access = Access::read_write;
                }
                return existing.parameter_index;
            }
        }
        auto copy = value;
        copy.parameter_index = static_cast<std::uint32_t>(output->parameters.size());
        copy.descriptor.name = "capture" + std::to_string(captures.size());
        output->parameters.push_back(copy.descriptor);
        captures.push_back(copy);
        return copy.parameter_index;
    }
    Frame clone(const RecordedFunction &source, const Frame *caller = nullptr, const CallSite *call = nullptr) {
        const auto &body = *source.body;
        Frame f{source,
                std::vector<NodeId>(body.nodes.size(), invalid_node),
                std::vector<std::uint32_t>(body.parameters.size(), ~0u),
                static_cast<std::uint32_t>(output->private_allocations.size()),
                static_cast<std::uint32_t>(output->shared_allocations.size()),
                static_cast<std::uint32_t>(output->tile_dots.size())};
        if (!caller) {
            if (options.capture_layout.empty()) {
                output->parameters = body.parameters;
                for (std::uint32_t i = 0; i < f.parameters.size(); ++i) {
                    f.parameters[i] = i;
                }
                captures = source.captures;
            } else {
                const auto explicit_count = body.parameters.size() - source.captures.size();
                output->parameters.assign(body.parameters.begin(), body.parameters.begin() + explicit_count);
                captures.assign(options.capture_layout.begin(), options.capture_layout.end());
                for (const auto &entry : captures) {
                    if (entry.parameter_index != output->parameters.size())
                        fail("recorded compilation capture layout is not contiguous");
                    output->parameters.push_back(entry.descriptor);
                }
                for (std::uint32_t i = 0; i < explicit_count; ++i) f.parameters[i] = i;
                for (const auto &entry : source.captures) f.parameters[entry.parameter_index] = capture(entry);
            }
        } else {
            for (std::size_t i = 0; i < source.formals.size(); ++i) {
                const auto &p = source.formals[i];
                const auto &a = call->arguments[i];
                if (p.mode == PassingMode::reference) {
                    f.nodes[p.node] = mapped(*caller, a.node);
                }
                if (p.mode == PassingMode::resource) {
                    f.parameters[p.resource_parameter] = caller->parameters.at(a.resource_parameter);
                }
            }
            for (const auto &c : source.captures) {
                f.parameters[c.parameter_index] = capture(c);
            }
        }
        output->private_allocations.insert(output->private_allocations.end(), body.private_allocations.begin(),
                                           body.private_allocations.end());
        if (!chain.empty())
            diagnostics.expansion_sources[chain.back().contribution].private_allocations +=
                body.private_allocations.size();
        output->shared_allocations.insert(output->shared_allocations.end(), body.shared_allocations.begin(),
                                          body.shared_allocations.end());
        for (auto dot : body.tile_dots) {
            dot.shared_a += f.shared_base;
            dot.shared_b += f.shared_base;
            dot.private_output += f.private_base;
            output->tile_dots.push_back(dot);
        }
        std::vector<bool> copied(body.nodes.size());
        for (const auto &n : body.nodes) {
            if (f.nodes[n.id] == invalid_node) {
                f.nodes[n.id] = node(n);
                copied[n.id] = true;
            }
        }
        for (const auto &n : body.nodes) {
            if (!copied[n.id]) {
                continue;
            }
            auto &target = output->node(f.nodes[n.id]);
            for (auto &operand : target.operands) {
                operand = mapped(f, operand);
            }
            switch (target.kind) {
            case NodeKind::buffer_size:
            case NodeKind::buffer_read:
            case NodeKind::uniform_read:
            case NodeKind::texture_size:
            case NodeKind::texture_read:
            case NodeKind::texture_sample_level:
            case NodeKind::atomic_fetch_add:
            case NodeKind::trace_closest:
            case NodeKind::trace_occluded:
                if (target.index >= f.parameters.size() || f.parameters[target.index] == ~0u) {
                    fail("Callable resource node has an unbound parameter", target.location);
                }
                target.index = f.parameters[target.index];
                if (target.kind == NodeKind::texture_sample_level) {
                    target.immediate[0] = f.parameters.at(target.immediate[0]);
                }
                break;
            case NodeKind::private_read:
                target.index += f.private_base;
                break;
            case NodeKind::shared_read:
                target.index += f.shared_base;
                break;
            default:
                break;
            }
        }
        return f;
    }
    void reset_private(const Frame &frame, BlockId destination) {
        for (std::size_t i = 0; i < frame.source.body->private_allocations.size(); ++i) {
            const auto &a = frame.source.body->private_allocations[i];
            auto induction = node(Node{.kind = NodeKind::local, .type = type_of<std::uint32_t>()});
            auto body = block();
            emit(body, Statement{.kind = StatementKind::private_write,
                                 .operands = {induction, zero(a.element_type), invalid_node, invalid_node},
                                 .index = frame.private_base + static_cast<std::uint32_t>(i)});
            emit(destination, Statement{.kind = StatementKind::for_,
                                        .operands = {induction, constant(type_of<std::uint32_t>()),
                                                     constant(type_of<std::uint32_t>(), a.count),
                                                     constant(type_of<std::uint32_t>(), 1)},
                                        .body = body});
        }
    }
    void call(const Frame &caller, const CallSite &site, BlockId destination, unsigned depth) {
        if (depth > 64) {
            expansion_limit("Callable expansion exceeded depth 64", site.location);
        }
        enter(*site.callee, site.location);
        auto callee = clone(*site.callee, &caller, &site);
        std::vector<NodeId> results;
        for (auto id : site.results) {
            auto target = mapped(caller, id);
            emit(destination, Statement{.kind = StatementKind::declare_local,
                                        .operands = {target, invalid_node, invalid_node, invalid_node},
                                        .location = site.location});
            results.push_back(target);
        }
        for (std::size_t i = 0; i < site.callee->formals.size(); ++i) {
            auto &formal = site.callee->formals[i];
            if (formal.mode != PassingMode::value) {
                continue;
            }
            emit(destination,
                 Statement{.kind = StatementKind::declare_local,
                           .operands = {mapped(callee, formal.node), mapped(caller, site.arguments[i].node),
                                        invalid_node, invalid_node},
                           .location = site.location});
        }
        reset_private(callee, destination);
        auto done = local(destination, type_of<bool>(), constant(type_of<bool>()), site.location);
        emit_range(callee, site.callee->body->entry_block, 0, destination, done, results, depth + 1);
        chain.pop_back();
    }
    bool emit_range(const Frame &f, BlockId source_block, std::size_t start, BlockId destination, NodeId done,
                    const std::vector<NodeId> &results, unsigned depth) {
        const auto &statements = f.source.body->block(source_block).statements;
        bool any_return = false;
        for (std::size_t i = start; i < statements.size(); ++i) {
            if (const auto *c = call_at(f.source, source_block, i)) {
                try {
                    call(f, *c, destination, depth);
                } catch (Failure &e) {
                    e.error.message = "call to " + c->callee->body->name + ": " + e.error.message;
                    throw;
                }
                continue;
            }
            if (const auto *r = return_at(f.source, source_block, i)) {
                for (std::size_t k = 0; k < results.size(); ++k) {
                    assign(destination, results[k], mapped(f, r->values[k]), r->location);
                }
                assign(destination, done, constant(type_of<bool>(), 1), r->location);
                return true;
            }
            auto statement = statements[i];
            if (f.source.callable && statement.kind == StatementKind::return_) {
                fail("Callable contains a return outside its recorded return domain", statement.location);
            }
            for (auto &operand : statement.operands) {
                operand = mapped(f, operand);
            }
            if (statement.kind == StatementKind::buffer_write || statement.kind == StatementKind::texture_write) {
                statement.index = f.parameters.at(statement.index);
            }
            if (statement.kind == StatementKind::private_write) {
                statement.index += f.private_base;
            }
            if (statement.kind == StatementKind::shared_write) {
                statement.index += f.shared_base;
            }
            if (statement.kind == StatementKind::tile_dot) {
                statement.index += f.tile_dot_base;
            }
            bool returns = false;
            if (statement.body != invalid_block) {
                auto source = statement.body;
                statement.body = block();
                returns = emit_range(f, source, 0, statement.body, done, results, depth);
                const bool loop = statement.kind == StatementKind::for_ || statement.kind == StatementKind::while_ ||
                                  statement.kind == StatementKind::loop;
                if (loop && returns && done != invalid_node) {
                    auto exit = block();
                    emit(exit, Statement{.kind = StatementKind::break_});
                    emit(statement.body, Statement{.kind = StatementKind::if_,
                                                   .operands = {done, invalid_node, invalid_node, invalid_node},
                                                   .body = exit});
                }
            }
            if (statement.else_body != invalid_block) {
                auto source = statement.else_body;
                statement.else_body = block();
                returns |= emit_range(f, source, 0, statement.else_body, done, results, depth);
            }
            emit(destination, std::move(statement));
            any_return |= returns;
            if (returns && done != invalid_node && i + 1 < statements.size()) {
                auto tail = block();
                auto condition = node(Node{.kind = NodeKind::unary,
                                           .type = type_of<bool>(),
                                           .operands = {done, invalid_node, invalid_node, invalid_node},
                                           .unary = UnaryOp::logical_not});
                emit(destination, Statement{.kind = StatementKind::if_,
                                            .operands = {condition, invalid_node, invalid_node, invalid_node},
                                            .body = tail});
                emit_range(f, source_block, i + 1, tail, done, results, depth);
                return true;
            }
        }
        return any_return;
    }

  public:
    explicit Inliner(PreparationDiagnostics report, EntryPreparationOptions settings)
        : diagnostics{std::move(report)}, options{settings} {}
    PreparedEntry run(const RecordedFunction &source) {
        if (source.callable) {
            fail("finalize_entry requires an entry function");
        }
        output->name = source.body->name;
        output->entry = source.body->entry;
        output->dimensions = source.body->dimensions;
        enter(source, {});
        const auto begin = std::chrono::steady_clock::now();
        output->entry_block = block();
        auto frame = clone(source);
        emit_range(frame, source.body->entry_block, 0, output->entry_block, invalid_node, {}, 0);
        diagnostics.expansion_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        diagnostics.expanded = measure(*output);
        const auto validation_begin = std::chrono::steady_clock::now();
        if (auto valid = validate(*output); !valid) {
            throw Failure{valid.error()};
        }
        diagnostics.expanded_validation_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - validation_begin).count();
        return {std::move(output), std::move(captures), std::move(diagnostics)};
    }
};
} // namespace

std::expected<void, Error> validate_recorded(const RecordedFunction &function) {
    try {
        GraphValidator{}.visit(function);
        return {};
    } catch (const Failure &e) {
        return std::unexpected(e.error);
    } catch (const std::exception &e) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = e.what()});
    }
}

std::expected<PreparedEntry, Error> describe_entry(const std::shared_ptr<const RecordedFunction> &function) {
    if (!function || function->callable)
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "expected a recorded entry"});
    PreparedEntry result;
    const auto begin = std::chrono::steady_clock::now();
    if (auto valid = validate_recorded(*function); !valid) return std::unexpected(valid.error());
    if (auto valid = validation::validate_uniformity(*function); !valid) return std::unexpected(valid.error());
    result.diagnostics.record_validation_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    auto signature = std::make_shared<Function>();
    signature->name = function->body->name;
    signature->entry = function->body->entry;
    signature->dimensions = function->body->dimensions;
    signature->parameters = function->body->parameters;
    result.captures = function->captures;
    std::unordered_set<const RecordedFunction *> seen;
    std::function<void(const RecordedFunction &)> visit = [&](const RecordedFunction &source) {
        if (!seen.insert(&source).second) return;
        const auto m = measure(*source.body);
        auto &r = result.diagnostics.recorded;
        r.functions += m.functions;
        r.nodes += m.nodes;
        r.locals += m.locals;
        r.blocks += m.blocks;
        r.statements += m.statements;
        r.parameters += m.parameters;
        r.private_allocations += m.private_allocations;
        r.private_bytes += m.private_bytes;
        r.shared_allocations += m.shared_allocations;
        r.shared_bytes += m.shared_bytes;
        for (const auto &capture : source.captures) {
            auto existing = std::find_if(result.captures.begin(), result.captures.end(), [&](const auto &other) {
                return other.resource == capture.resource && other.descriptor.kind == capture.descriptor.kind &&
                       other.descriptor.element_type == capture.descriptor.element_type;
            });
            if (existing != result.captures.end()) {
                if (existing->device_id != capture.device_id)
                    fail("captured resource has inconsistent device identity");
                if (existing->descriptor.access != capture.descriptor.access) {
                    existing->descriptor.access = Access::read_write;
                    signature->parameters[existing->parameter_index].access = Access::read_write;
                }
            } else {
                auto entry = capture;
                entry.parameter_index = static_cast<std::uint32_t>(signature->parameters.size());
                entry.descriptor.name = "capture" + std::to_string(result.captures.size());
                signature->parameters.push_back(entry.descriptor);
                result.captures.push_back(std::move(entry));
            }
        }
        // Visit calls in structured execution order, matching ordinary expansion.
        std::function<void(BlockId)> block = [&](BlockId id) {
            const auto &statements = source.body->block(id).statements;
            for (std::size_t i = 0; i < statements.size(); ++i) {
                if (return_at(source, id, i)) break;
                if (const auto *site = call_at(source, id, i)) visit(*site->callee);
                if (statements[i].body != invalid_block) block(statements[i].body);
                if (statements[i].else_body != invalid_block) block(statements[i].else_body);
            }
        };
        block(source.body->entry_block);
    };
    try {
        visit(*function);
        result.function = std::move(signature);
        return result;
    } catch (const Failure &failure) {
        return std::unexpected(failure.error);
    }
}

std::expected<PreparedEntry, Error> finalize_entry(const std::shared_ptr<const RecordedFunction> &function,
                                                   EntryPreparationOptions options) {
    if (!function) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "empty recorded entry"});
    }
    PreparationDiagnostics diagnostics;
    const auto begin = std::chrono::steady_clock::now();
    if (auto valid = validate_recorded(*function); !valid) {
        return std::unexpected(valid.error());
    }
    diagnostics.record_validation_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    std::unordered_set<const RecordedFunction *> seen;
    std::function<void(const RecordedFunction &)> count = [&](const RecordedFunction &source) {
        if (!seen.insert(&source).second) return;
        const auto m = measure(*source.body);
        auto &r = diagnostics.recorded;
        r.functions += m.functions;
        r.nodes += m.nodes;
        r.locals += m.locals;
        r.blocks += m.blocks;
        r.statements += m.statements;
        r.parameters += m.parameters;
        r.private_allocations += m.private_allocations;
        r.private_bytes += m.private_bytes;
        r.shared_allocations += m.shared_allocations;
        r.shared_bytes += m.shared_bytes;
        for (const auto &call : source.calls) count(*call.callee);
    };
    count(*function);
    try {
        return Inliner{std::move(diagnostics), options}.run(*function);
    } catch (const Failure &e) {
        return std::unexpected(e.error);
    } catch (const std::exception &e) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = e.what()});
    }
}

std::string dump_recorded(const RecordedFunction &function) {
    std::ostringstream out;
    std::unordered_set<const RecordedFunction *> seen;
    std::function<void(const RecordedFunction &)> visit = [&](const RecordedFunction &f) {
        if (!seen.insert(&f).second) {
            return;
        }
        out << (f.callable ? "callable " : "entry ") << (f.body ? f.body->name : "<empty>") << '\n';
        if (f.body) {
            out << dump(*f.body);
        }
        for (const auto &c : f.calls) {
            out << "  call ^bb" << c.block << ':' << c.statement << " -> "
                << (c.callee && c.callee->body ? c.callee->body->name : "<empty>") << '\n';
        }
        for (const auto &r : f.returns) {
            out << "  return ^bb" << r.block << ':' << r.statement;
            for (auto value : r.values) {
                out << " %" << value;
            }
            out << '\n';
        }
        for (const auto &candidate : f.dispatch_cases)
            out << "  dispatch ^bb" << candidate.block << ':' << candidate.statement << " selector %"
                << candidate.selector << " case " << candidate.tag << " default retained\n";
        for (const auto &c : f.calls) {
            if (c.callee) {
                visit(*c.callee);
            }
        }
    };
    visit(function);
    return out.str();
}
} // namespace runes::ir
