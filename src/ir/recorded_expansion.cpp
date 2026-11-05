#include <runes/ir/recorded_function.hpp>
#include <runes/ir/aggregate.hpp>
#include <runes/ir/collective.hpp>
#include "validation_detail.hpp"
#include "validation_stages.hpp"
#include "integer_folding.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <functional>
#include <sstream>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "recorded_sites.hpp"

namespace runes::ir {
using recording::Failure;
using recording::fail;
using recording::RecordedSites;
namespace {
class Inliner {
    std::shared_ptr<Function> output = std::make_shared<Function>();
    std::vector<CapturedResource> captures;
    std::size_t statement_count{0};
    PreparationDiagnostics diagnostics;
    EntryPreparationOptions options;
    // Only literal values are tracked. A saved Value remains a value, never a
    // deferred expression that can observe a later write to its source Var.
    using IntegerDomain = std::array<std::vector<std::uint32_t>, 4>;
    struct Fact {
        std::optional<Node> literal;
        IntegerDomain integers;
        bool known() const {
            return literal.has_value() ||
                   std::any_of(integers.begin(), integers.end(), [](const auto &lane) { return !lane.empty(); });
        }
    };
    using Facts = std::unordered_map<NodeId, Fact>;
    Facts facts;
    std::vector<std::pair<NodeId, Fact>> fact_history;
    unsigned fact_scope_depth{};
    Fact current_fact(NodeId id) const {
        const auto found = facts.find(id);
        return found == facts.end() ? Fact{} : found->second;
    }
    void remember(NodeId id, Fact value) {
        const auto previous = facts.find(id);
        if (!value.known() && previous == facts.end()) return;
        if (fact_scope_depth) fact_history.emplace_back(id, previous == facts.end() ? Fact{} : previous->second);
        if (value.known())
            facts.insert_or_assign(id, std::move(value));
        else
            facts.erase(id);
    }
    Facts rollback_facts(std::size_t checkpoint) {
        Facts changes;
        while (fact_history.size() > checkpoint) {
            auto [id, previous] = std::move(fact_history.back());
            fact_history.pop_back();
            // The first visit while walking backwards is this arm's final
            // value. Then restore the entry facts for the sibling arm.
            if (!changes.contains(id)) changes.emplace(id, current_fact(id));
            if (previous.known())
                facts.insert_or_assign(id, std::move(previous));
            else
                facts.erase(id);
        }
        return changes;
    }
    void join_facts(const Facts &yes, const Facts &no) {
        std::unordered_set<NodeId> changed;
        for (const auto &[id, value] : yes) changed.insert(id);
        for (const auto &[id, value] : no) changed.insert(id);
        for (const auto id : changed) {
            const auto incoming = current_fact(id);
            const auto y = yes.find(id), n = no.find(id);
            const auto &a = y == yes.end() ? incoming : y->second;
            const auto &b = n == no.end() ? incoming : n->second;
            Fact merged;
            if (a.literal && b.literal && a.literal->type == b.literal->type &&
                a.literal->immediate == b.literal->immediate)
                merged.literal = a.literal;
            for (unsigned lane = 0; lane < 4; ++lane) {
                if (a.integers[lane].empty() || b.integers[lane].empty()) continue;
                auto &values = merged.integers[lane];
                values = a.integers[lane];
                for (const auto word : b.integers[lane])
                    if (std::find(values.begin(), values.end(), word) == values.end()) values.push_back(word);
                if (values.size() > 64) values.clear();
            }
            remember(id, std::move(merged));
        }
    }
    IntegerDomain integer_domain(NodeId id, unsigned depth = 0, bool anchored = false) const {
        if (!options.specialize_calls || id == invalid_node || depth > 128) return {};
        const auto &n = output->node(id);
        if (n.type.is_matrix() || (!n.type.is_integer() && !n.type.is_bool())) return {};
        IntegerDomain result;
        if (n.kind == NodeKind::constant) {
            for (unsigned lane = 0; lane < n.type.lanes; ++lane) result[lane] = {n.immediate[lane]};
        } else if (n.kind == NodeKind::local) {
            if (auto found = facts.find(id); found != facts.end()) return found->second.integers;
        } else if (n.kind == NodeKind::extract) {
            result[0] = integer_domain(n.operands[0], depth + 1, anchored)[n.index];
        } else if (n.kind == NodeKind::construct) {
            for (unsigned lane = 0; lane < n.type.lanes; ++lane)
                result[lane] = integer_domain(n.operands[lane], depth + 1, anchored)[0];
        } else if (n.kind == NodeKind::unary || n.kind == NodeKind::cast || n.kind == NodeKind::bitcast) {
            result = integer_domain(n.operands[0], depth + 1, anchored);
            const auto input = output->node(n.operands[0]).type;
            for (auto &lane : result) {
                for (auto &word : lane) {
                    if (n.kind == NodeKind::unary)
                        word = n.unary == UnaryOp::negate ? 0u - word : n.unary == UnaryOp::bit_not ? ~word : word == 0;
                    else if (n.kind == NodeKind::cast && (input.is_bool() || n.type.is_bool()))
                        word = word != 0;
                }
                std::sort(lane.begin(), lane.end());
                lane.erase(std::unique(lane.begin(), lane.end()), lane.end());
            }
        } else if (n.kind == NodeKind::binary) {
            const auto a = integer_domain(n.operands[0], depth + 1, anchored);
            const auto b = integer_domain(n.operands[1], depth + 1, anchored);
            const auto input = output->node(n.operands[0]).type.scalar;
            for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
                if (a[lane].empty() || b[lane].empty() || a[lane].size() * b[lane].size() > 256) continue;
                bool complete = true;
                auto &values = result[lane];
                for (auto x : a[lane]) {
                    for (auto y : b[lane]) {
                        const auto word = detail::integer_binary_word(n.binary, input, x, y);
                        if (!word) {
                            complete = false;
                            break;
                        }
                        if (std::find(values.begin(), values.end(), *word) == values.end()) values.push_back(*word);
                        if (values.size() > 64) {
                            complete = false;
                            break;
                        }
                    }
                    if (!complete) break;
                }
                if (!complete) values.clear();
            }
        } else if (anchored && n.kind == NodeKind::buffer_read) {
            const auto table = std::find_if(options.immutable_buffers.begin(), options.immutable_buffers.end(),
                                            [&](const auto &facts) { return facts.parameter_index == n.index; });
            if (table == options.immutable_buffers.end() ||
                output->parameters[n.index].access != ResourceAccess::read ||
                table->type != output->parameters[n.index].element_type || !table->count ||
                !table->type.scalar_count() || table->words.size() / table->type.scalar_count() != table->count ||
                table->words.size() % table->type.scalar_count() != 0)
                return {};
            const auto index = literal(n.operands[0], depth + 1);
            const auto first = index ? std::size_t(index->immediate[0]) : 0;
            if (first >= table->count) return {};
            const auto end = index ? first + 1 : table->count;
            for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
                auto &values = result[lane];
                for (auto row = first; row < end; ++row) {
                    const auto word = table->words[row * table->type.scalar_count() + n.immediate[1] + lane];
                    if (std::find(values.begin(), values.end(), word) == values.end()) values.push_back(word);
                    if (values.size() > 64) {
                        values.clear();
                        break;
                    }
                }
            }
        }
        return result;
    }
    std::optional<Node> literal(NodeId id, unsigned depth = 0, bool anchored = false,
                                const IntegerDomain *computed_integers = nullptr) const {
        if (!options.specialize_calls || id == invalid_node || depth > 128) return {};
        const auto &n = output->node(id);
        const auto subnormal = [](std::uint32_t word) {
            return (word & 0x7f800000u) == 0 && (word & 0x007fffffu) != 0;
        };
        if (n.kind == NodeKind::constant) {
            // Keep the recorded constant, without using a host-preserved
            // denormal to select a branch on a flush-to-zero device.
            if (n.type.scalar == ScalarKind::f32)
                for (unsigned lane = 0; lane < n.type.lanes; ++lane)
                    if (subnormal(n.immediate[lane])) return {};
            return n;
        }
        if (n.kind == NodeKind::local) {
            auto found = facts.find(id);
            return found == facts.end() ? std::optional<Node>{} : found->second.literal;
        }
        if (n.type.is_matrix()) return {};
        if (anchored && n.kind == NodeKind::buffer_read) {
            const auto table = std::find_if(options.immutable_buffers.begin(), options.immutable_buffers.end(),
                                            [&](const auto &facts) { return facts.parameter_index == n.index; });
            if (table == options.immutable_buffers.end() ||
                output->parameters[n.index].access != ResourceAccess::read ||
                table->type != output->parameters[n.index].element_type || !table->count ||
                !table->type.scalar_count() || table->words.size() / table->type.scalar_count() != table->count ||
                table->words.size() % table->type.scalar_count() != 0)
                return {};
            auto index = literal(n.operands[0], depth + 1);
            const auto first = index ? std::size_t(index->immediate[0]) : 0;
            if (first >= table->count) return {};
            const auto end = index ? first + 1 : table->count;
            Node value{.kind = NodeKind::constant, .type = n.type};
            for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
                const auto word = table->words[first * table->type.scalar_count() + n.immediate[1] + lane];
                if (n.type.scalar == ScalarKind::f32 && subnormal(word)) return {};
                for (auto row = first + 1; row < end; ++row)
                    if (table->words[row * table->type.scalar_count() + n.immediate[1] + lane] != word) return {};
                value.immediate[lane] = word;
            }
            return value;
        }
        // A single-valued integer column or computed domain can reject a call
        // before cloning its body. The original read/operation remains anchored.
        if (n.type.is_integer() || n.type.is_bool()) {
            const auto inferred = computed_integers ? IntegerDomain{} : integer_domain(id, depth + 1, anchored);
            const auto &values = computed_integers ? *computed_integers : inferred;
            Node result{.kind = NodeKind::constant, .type = n.type};
            bool complete = true;
            for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
                if (values[lane].size() != 1) {
                    complete = false;
                    break;
                }
                result.immediate[lane] = values[lane][0];
            }
            if (complete) return result;
        }
        auto a = literal(n.operands[0], depth + 1, anchored);
        if (!a) return {};
        Node value{.kind = NodeKind::constant, .type = n.type};
        if (n.kind == NodeKind::extract && !a->type.is_matrix()) {
            value.immediate[0] = a->immediate[n.index];
            return value;
        }
        if (n.kind == NodeKind::unary && n.unary == UnaryOp::logical_not) {
            for (unsigned lane = 0; lane < n.type.lanes; ++lane) value.immediate[lane] = !a->immediate[lane];
            return value;
        }
        if (n.kind != NodeKind::binary || !n.type.is_bool()) return {};
        auto b = literal(n.operands[1], depth + 1, anchored);
        if (!b) return {};
        for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
            auto compare = [&](auto x, auto y) -> std::optional<bool> {
                switch (n.binary) {
                case BinaryOp::equal:
                    return x == y;
                case BinaryOp::not_equal:
                    return x != y;
                case BinaryOp::less:
                    return x < y;
                case BinaryOp::less_equal:
                    return x <= y;
                case BinaryOp::greater:
                    return x > y;
                case BinaryOp::greater_equal:
                    return x >= y;
                case BinaryOp::logical_and:
                    return bool(x) && bool(y);
                case BinaryOp::logical_or:
                    return bool(x) || bool(y);
                default:
                    return {};
                }
            };
            const auto x = a->immediate[lane], y = b->immediate[lane];
            if (a->type.scalar == ScalarKind::f32) {
                const auto result = compare(std::bit_cast<float>(x), std::bit_cast<float>(y));
                if (!result) return {};
                value.immediate[lane] = *result;
            } else {
                const auto result = detail::integer_binary_word(n.binary, a->type.scalar, x, y);
                if (!result) return {};
                value.immediate[lane] = *result;
            }
        }
        return value;
    }
    struct ExpansionFrame {
        const RecordedFunction *source;
        SourceLocation site;
        std::size_t contribution;
    };
    std::vector<ExpansionFrame> chain;
    std::unordered_map<const RecordedFunction *, std::size_t> contribution_indices;
    std::unordered_map<const RecordedFunction *, RecordedSites> site_indices;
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
        const RecordedSites &sites;
        std::vector<NodeId> nodes;
        std::vector<std::uint32_t> parameters;
        std::uint32_t private_base, shared_base, tile_dot_base;
        std::unordered_map<const Statement *, const DispatchCaseSite *> dispatch_cases;
    };
    void loop_writes(const Frame &frame, BlockId id, std::unordered_set<NodeId> &writes) const {
        if (id == invalid_block) return;
        const auto &statements = frame.source.body->block(id).statements;
        for (std::size_t i = 0; i < statements.size(); ++i) {
            const auto &statement = statements[i];
            if (statement.kind == StatementKind::declare_local || statement.kind == StatementKind::assign_local ||
                statement.kind == StatementKind::for_)
                writes.insert(frame.nodes.at(statement.operands[0]));
            if (const auto *call = frame.sites.at(id, i).call)
                for (const auto &argument : call->arguments)
                    if (argument.mode == PassingMode::reference) writes.insert(frame.nodes.at(argument.node));
            loop_writes(frame, statement.body, writes);
            loop_writes(frame, statement.else_body, writes);
        }
    }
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
        if (options.specialize_calls &&
            (s.kind == StatementKind::declare_local || s.kind == StatementKind::assign_local)) {
            // The initializer is still emitted, including any trapping read.
            auto integers = integer_domain(s.operands[1], 0, true);
            auto known = literal(s.operands[1], 0, true, &integers);
            remember(s.operands[0], {std::move(known), std::move(integers)});
        }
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
                    existing.descriptor.access = ResourceAccess::read_write;
                    output->parameters[existing.parameter_index].access = ResourceAccess::read_write;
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
                site_indices.try_emplace(&source, source).first->second,
                std::vector<NodeId>(body.nodes.size(), invalid_node),
                std::vector<std::uint32_t>(body.parameters.size(), ~0u),
                static_cast<std::uint32_t>(output->private_allocations.size()),
                static_cast<std::uint32_t>(output->shared_allocations.size()),
                static_cast<std::uint32_t>(output->tile_dots.size())};
        for (const auto &candidate : source.dispatch_cases)
            f.dispatch_cases.emplace(&body.block(candidate.block).statements[candidate.statement], &candidate);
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
            const auto site = f.sites.at(source_block, i);
            if (const auto *c = site.call) {
                try {
                    call(f, *c, destination, depth);
                } catch (Failure &e) {
                    e.error.message = "call to " + c->callee->body->name + ": " + e.error.message;
                    throw;
                }
                continue;
            }
            if (const auto *r = site.returned) {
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
            if (options.specialize_calls && statement.kind == StatementKind::if_) {
                std::optional<Node> condition;
                if (const auto found = f.dispatch_cases.find(&statements[i]); found != f.dispatch_cases.end()) {
                    const auto &candidate = *found->second;
                    const auto domain = integer_domain(mapped(f, candidate.selector));
                    if (!domain[0].empty()) {
                        const bool matches =
                            std::find(domain[0].begin(), domain[0].end(), candidate.tag) != domain[0].end();
                        if (!matches || domain[0].size() == 1)
                            condition = Node{.kind = NodeKind::constant,
                                             .type = type_of<bool>(),
                                             .immediate = {std::uint32_t(matches)}};
                    }
                }
                if (!condition) condition = literal(statement.operands[0]);
                if (condition && condition->type.lanes == 1) {
                    const auto selected = condition->immediate[0] ? statements[i].body : statements[i].else_body;
                    const bool returns =
                        selected != invalid_block && emit_range(f, selected, 0, destination, done, results, depth);
                    any_return |= returns;
                    // A known branch containing a return still needs the same
                    // done guard as an ordinary conditional return.
                    if (returns && done != invalid_node && i + 1 < statements.size()) {
                        auto tail = block();
                        auto condition_node = node(Node{.kind = NodeKind::unary,
                                                        .type = type_of<bool>(),
                                                        .operands = {done, invalid_node, invalid_node, invalid_node},
                                                        .unary = UnaryOp::logical_not});
                        emit(destination,
                             Statement{.kind = StatementKind::if_,
                                       .operands = {condition_node, invalid_node, invalid_node, invalid_node},
                                       .body = tail});
                        emit_range(f, source_block, i + 1, tail, done, results, depth);
                        return true;
                    }
                    continue;
                }
            }
            const bool loop = statement.kind == StatementKind::for_ || statement.kind == StatementKind::while_ ||
                              statement.kind == StatementKind::loop;
            // Only backedge definitions invalidate an incoming fact. Other
            // values (including immutable snapshots) survive an unrelated loop.
            std::unordered_set<NodeId> writes;
            if (loop) {
                loop_writes(f, statements[i].body, writes);
                if (statement.kind == StatementKind::for_) writes.insert(statement.operands[0]);
                for (auto id : writes) remember(id, {});
            }
            const bool conditional = statement.kind == StatementKind::if_;
            const auto checkpoint = fact_history.size();
            if (conditional) ++fact_scope_depth;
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
            const auto after_body = conditional ? rollback_facts(checkpoint) : Facts{};
            if (statement.else_body != invalid_block) {
                auto source = statement.else_body;
                statement.else_body = block();
                returns |= emit_range(f, source, 0, statement.else_body, done, results, depth);
            }
            if (conditional) {
                const auto after_else = rollback_facts(checkpoint);
                --fact_scope_depth;
                join_facts(after_body, after_else);
            }
            if (loop)
                for (auto id : writes) remember(id, {});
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
        return Inliner{std::move(diagnostics), options}.run(*lower_aggregates(function));
    } catch (const Failure &e) {
        return std::unexpected(e.error);
    } catch (const std::exception &e) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = e.what()});
    }
}

} // namespace runes::ir
