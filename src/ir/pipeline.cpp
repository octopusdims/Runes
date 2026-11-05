#include <runes/ir/aggregate.hpp>
#include <runes/ir/pipeline.hpp>
#include "core/reachable_blocks.hpp"
#include "dataflow.hpp"
#include "epoch_memo.hpp"
#include "core/integer_folding.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <functional>
#include <limits>
#include <sstream>

namespace runes::ir {
namespace {
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}
bool integer_or_bool(Type t) { return !t.is_matrix() && (t.is_integer() || t.is_bool()); }
bool terminates(StatementKind k) {
    return k == StatementKind::return_ || k == StatementKind::break_ || k == StatementKind::continue_;
}

class Optimizer {
    Function &f;
    OptimizationStatistics &stats;
    std::vector<unsigned> writes;
    std::vector<NodeId> initializers, aliases;
    std::vector<std::uint8_t> visited;
    std::vector<std::int8_t> pure_memo;
    bool changed{};
    NodeId resolve(NodeId id) const {
        while (id != invalid_node && aliases[id] != id) {
            id = aliases[id];
        }
        return id;
    }
    void make_constant(Node &n, std::array<std::uint32_t, 4> words) {
        n.kind = NodeKind::constant;
        n.immutable = false;
        n.operands.fill(invalid_node);
        n.immediate = words;
        n.index = 0;
        n.unary = UnaryOp::negate;
        n.binary = BinaryOp::add;
        n.intrinsic = IntrinsicOp::sqrt;
        changed = true;
        ++stats.constants_folded;
    }
    bool fold_binary(const Node &n, const Node &a, const Node &b, std::array<std::uint32_t, 4> &out) const {
        if (!integer_or_bool(a.type)) return false;
        for (unsigned i = 0; i < n.type.lanes; ++i) {
            const auto word =
                runes::detail::integer_binary_word(n.binary, a.type.scalar, a.immediate[i], b.immediate[i]);
            if (!word) return false;
            out[i] = *word;
        }
        return true;
    }
    void fold_node(NodeId id) {
        auto &n = f.node(id);
        if (n.kind == NodeKind::local && !writes[id] && initializers[id] != invalid_node) {
            const auto source = resolve(initializers[id]);
            const auto &value = f.node(source);
            // A snapshot can be replaced only by an exact constant or another
            // immutable snapshot. Never substitute its read/arithmetic tree.
            if (value.kind == NodeKind::constant || (value.kind == NodeKind::local && !writes[source])) {
                aliases[id] = source;
                changed |= source != id;
                ++stats.copies_propagated;
            }
            return;
        }
        for (auto &operand : n.operands) {
            const auto replacement = resolve(operand);
            changed |= replacement != operand;
            operand = replacement;
        }
        if (!integer_or_bool(n.type)) return;
        std::array<std::uint32_t, 4> out{};
        auto constant = [&](unsigned i) {
            return n.operands[i] != invalid_node && f.node(n.operands[i]).kind == NodeKind::constant;
        };
        if (n.kind == NodeKind::binary && constant(0) && constant(1)) {
            if (fold_binary(n, f.node(n.operands[0]), f.node(n.operands[1]), out)) make_constant(n, out);
        } else if (n.kind == NodeKind::unary && constant(0)) {
            const auto &a = f.node(n.operands[0]);
            if (!integer_or_bool(a.type)) return;
            for (unsigned i = 0; i < n.type.lanes; ++i)
                out[i] = n.unary == UnaryOp::negate    ? 0u - a.immediate[i]
                         : n.unary == UnaryOp::bit_not ? ~a.immediate[i]
                                                       : a.immediate[i] == 0;
            make_constant(n, out);
        } else if ((n.kind == NodeKind::cast || n.kind == NodeKind::bitcast) && constant(0)) {
            const auto &a = f.node(n.operands[0]);
            if (!integer_or_bool(a.type)) return;
            for (unsigned i = 0; i < n.type.lanes; ++i)
                out[i] = n.type.is_bool() || a.type.is_bool() ? a.immediate[i] != 0 : a.immediate[i];
            make_constant(n, out);
        } else if (n.kind == NodeKind::construct) {
            for (unsigned i = 0; i < n.type.lanes; ++i) {
                if (!constant(i)) return;
                out[i] = f.node(n.operands[i]).immediate[0];
            }
            make_constant(n, out);
        } else if (n.kind == NodeKind::extract && constant(0)) {
            const auto &a = f.node(n.operands[0]);
            if (!integer_or_bool(a.type)) return;
            out[0] = a.immediate[n.index];
            make_constant(n, out);
        }
    }
    void fold() {
        std::vector<NodeId> pending;
        for (NodeId root = 0; root < f.nodes.size(); ++root) {
            pending.push_back(root);
            while (!pending.empty()) {
                const auto id = pending.back();
                if (visited[id]) {
                    pending.pop_back();
                    if (visited[id] == 1) {
                        fold_node(id);
                        visited[id] = 2;
                    }
                    continue;
                }
                visited[id] = 1;
                const auto &n = f.node(id);
                // Process the validated dependencies before folding this node,
                // independently of node order and snapshot-chain length.
                if (n.kind == NodeKind::local && !writes[id] && initializers[id] != invalid_node)
                    pending.push_back(initializers[id]);
                else
                    for (auto operand : n.operands)
                        if (operand != invalid_node) pending.push_back(operand);
            }
        }
    }
    // Memory reads are deliberately impure here: dropping an unused read could
    // suppress bounds diagnostics, and substituting it could change ordering.
    bool pure(NodeId id, std::vector<std::int8_t> &memo) const {
        if (id == invalid_node) return true;
        if (memo[id] >= 0) return memo[id];
        const auto &n = f.node(id);
        bool result;
        switch (n.kind) {
        case NodeKind::constant:
        case NodeKind::local:
        case NodeKind::dispatch_id:
        case NodeKind::dispatch_size:
        case NodeKind::thread_id:
        case NodeKind::threadgroup_id:
        case NodeKind::threadgroup_size:
        case NodeKind::subgroup_size:
        case NodeKind::subgroup_lane_id:
        case NodeKind::stage_input:
        case NodeKind::vertex_id:
        case NodeKind::instance_id:
            result = true;
            break;
        case NodeKind::unary:
        case NodeKind::binary:
        case NodeKind::cast:
        case NodeKind::construct:
        case NodeKind::extract:
        case NodeKind::intrinsic:
        case NodeKind::bitcast:
            // Integer division and float-to-integer conversion can report
            // execution errors. A successfully folded constant is already
            // a constant node; leave every remaining such operation live.
            if (n.kind == NodeKind::binary && n.type.is_integer() &&
                (n.binary == BinaryOp::divide || n.binary == BinaryOp::modulo))
                result = false;
            else if (n.kind == NodeKind::cast && n.type.is_integer() &&
                     f.node(n.operands[0]).type.scalar == ScalarKind::f32)
                result = false;
            else
                result = std::all_of(n.operands.begin(), n.operands.end(),
                                     [&](NodeId operand) { return pure(operand, memo); });
            break;
        // Subgroup reductions are anchored collective effects, including
        // unused results; never propagate or discard the operation.
        case NodeKind::subgroup_sum:
            result = false;
            break;
        default:
            result = false;
            break;
        }
        memo[id] = static_cast<std::int8_t>(result);
        return result;
    }
    void rewrite_block(BlockId id) {
        std::vector<Statement> result;
        for (auto s : f.block(id).statements) {
            for (unsigned i = 0; i < s.operands.size(); ++i) {
                const bool target = i == 0 && (s.kind == StatementKind::declare_local ||
                                               s.kind == StatementKind::assign_local || s.kind == StatementKind::for_);
                if (!target) {
                    const auto replacement = resolve(s.operands[i]);
                    changed |= replacement != s.operands[i];
                    s.operands[i] = replacement;
                }
            }
            if (s.body != invalid_block) rewrite_block(s.body);
            if (s.else_body != invalid_block) rewrite_block(s.else_body);
            if (s.kind == StatementKind::declare_local && aliases[s.operands[0]] != s.operands[0]) {
                ++stats.dead_statements_removed;
                continue;
            }
            if (s.kind == StatementKind::expression) {
                if (pure(s.operands[0], pure_memo)) {
                    ++stats.dead_statements_removed;
                    continue;
                }
            }
            // Raster interfaces are currently derived from all recorded output
            // statements. Retain their structured control flow/interface schema
            // until interfaces have independent IR metadata.
            if (f.entry == EntryKind::compute && s.kind == StatementKind::if_ &&
                f.node(s.operands[0]).kind == NodeKind::constant) {
                const auto chosen = f.node(s.operands[0]).immediate[0] ? s.body : s.else_body;
                if (chosen != invalid_block) {
                    const auto &values = f.block(chosen).statements;
                    result.insert(result.end(), values.begin(), values.end());
                }
                ++stats.branches_removed;
                changed = true;
            } else if (f.entry == EntryKind::compute && s.kind == StatementKind::while_ &&
                       f.node(s.operands[0]).kind == NodeKind::constant && !f.node(s.operands[0]).immediate[0]) {
                ++stats.branches_removed;
                changed = true;
            } else
                result.push_back(std::move(s));
            if (f.entry == EntryKind::compute && !result.empty() && terminates(result.back().kind)) break;
        }
        changed |= result.size() != f.block(id).statements.size();
        f.block(id).statements = std::move(result);
    }
    void prune_dead_values() {
        // Only erase an unused immutable declaration with a pure initializer.
        // Keep all writes and every anchored memory/effect operation.
        std::vector<std::uint8_t> needed(f.nodes.size()), blocks(f.blocks.size());
        std::vector<NodeId> remaining_initializers(f.nodes.size(), invalid_node);
        std::vector<NodeId> pending;
        auto use = [&](NodeId id) {
            if (id == invalid_node || needed[id]) return;
            needed[id] = 1;
            pending.push_back(id);
        };
        std::function<void(BlockId)> scan = [&](BlockId id) {
            if (blocks[id]) return;
            blocks[id] = 1;
            for (const auto &s : f.block(id).statements) {
                if (s.kind == StatementKind::declare_local) remaining_initializers[s.operands[0]] = s.operands[1];
                if (s.kind != StatementKind::declare_local || writes[s.operands[0]] || !pure(s.operands[1], pure_memo))
                    for (auto operand : s.operands) use(operand);
                if (s.body != invalid_block) scan(s.body);
                if (s.else_body != invalid_block) scan(s.else_body);
            }
        };
        scan(f.entry_block);
        // Follow snapshot dependencies without consuming one call frame per
        // declaration: even shallow expressions can form very long chains.
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            for (auto operand : f.node(id).operands) use(operand);
            if (f.node(id).kind == NodeKind::local) use(remaining_initializers[id]);
        }
        for (auto &b : f.blocks)
            if (blocks[b.id]) {
                auto &ss = b.statements;
                ss.erase(std::remove_if(ss.begin(), ss.end(),
                                        [&](const Statement &s) {
                                            const bool dead = s.kind == StatementKind::declare_local &&
                                                              !needed[s.operands[0]] && !writes[s.operands[0]] &&
                                                              pure(s.operands[1], pure_memo);
                                            if (dead) {
                                                ++stats.dead_statements_removed;
                                                changed = true;
                                            }
                                            return dead;
                                        }),
                         ss.end());
            }
    }
    void compact() {
        std::vector<bool> used_nodes(f.nodes.size()), used_blocks(f.blocks.size());
        std::vector<bool> used_private(f.private_allocations.size());
        std::function<void(NodeId)> use_node = [&](NodeId id) {
            if (id == invalid_node || used_nodes[id]) return;
            used_nodes[id] = true;
            const auto &n = f.node(id);
            if (n.kind == NodeKind::private_read) used_private[n.index] = true;
            for (auto operand : n.operands) use_node(operand);
        };
        std::vector<bool> used_dots(f.tile_dots.size());
        std::function<void(BlockId)> use_block = [&](BlockId id) {
            if (used_blocks[id]) return;
            used_blocks[id] = true;
            for (const auto &s : f.block(id).statements) {
                if (s.kind == StatementKind::private_write) used_private[s.index] = true;
                if (s.kind == StatementKind::tile_dot) {
                    used_dots[s.index] = true;
                    used_private[f.tile_dots[s.index].private_output] = true;
                }
                for (auto operand : s.operands) use_node(operand);
                if (s.body != invalid_block) use_block(s.body);
                if (s.else_body != invalid_block) use_block(s.else_body);
            }
        };
        use_block(f.entry_block);
        // Graphics keeps stage-input nodes even when no reachable statement
        // reads them. It must not scan an unreferenced block to preserve that
        // interface: those statements may hold operands validate() skipped.
        if (f.entry != EntryKind::compute)
            for (const auto &n : f.nodes)
                if (n.kind == NodeKind::stage_input) use_node(n.id);
        const auto all_used = [](const auto &used) {
            return std::all_of(used.begin(), used.end(), [](bool value) { return value; });
        };
        // Every old ID then maps to itself. Keep prior fold/prune changes and
        // statistics, but avoid rebuilding these unchanged outer vectors.
        if (all_used(used_nodes) && all_used(used_blocks) && all_used(used_dots) && all_used(used_private)) return;
        std::vector<NodeId> node_ids(f.nodes.size(), invalid_node);
        std::vector<BlockId> block_ids(f.blocks.size(), invalid_block);
        // Private addresses cannot escape ordinary IR. Keep every
        // reachable read, write and tile output; unused declarations need no
        // initialization, physical allocation or later content analysis.
        std::vector<std::uint32_t> private_ids(f.private_allocations.size());
        decltype(f.private_allocations) private_allocations;
        for (std::size_t i = 0; i < f.private_allocations.size(); ++i)
            if (used_private[i]) {
                private_ids[i] = static_cast<std::uint32_t>(private_allocations.size());
                private_allocations.push_back(std::move(f.private_allocations[i]));
            }
        std::vector<Node> nodes;
        std::vector<Block> blocks;
        std::vector<TileDot> dots;
        std::vector<std::uint32_t> dot_ids(f.tile_dots.size());
        for (std::size_t i = 0; i < f.tile_dots.size(); ++i)
            if (used_dots[i]) {
                dot_ids[i] = static_cast<std::uint32_t>(dots.size());
                dots.push_back(f.tile_dots[i]);
                dots.back().private_output = private_ids[dots.back().private_output];
            }
        for (const auto &n : f.nodes)
            if (used_nodes[n.id]) {
                node_ids[n.id] = static_cast<NodeId>(nodes.size());
                nodes.push_back(n);
            }
        for (const auto &b : f.blocks)
            if (used_blocks[b.id]) {
                block_ids[b.id] = static_cast<BlockId>(blocks.size());
                blocks.push_back(b);
            }
        for (auto &n : nodes) {
            n.id = node_ids[n.id];
            if (n.kind == NodeKind::private_read) n.index = private_ids[n.index];
            for (auto &operand : n.operands)
                if (operand != invalid_node) operand = node_ids[operand];
        }
        for (auto &b : blocks) {
            b.id = block_ids[b.id];
            for (auto &s : b.statements) {
                if (s.kind == StatementKind::tile_dot) s.index = dot_ids[s.index];
                if (s.kind == StatementKind::private_write) s.index = private_ids[s.index];
                for (auto &operand : s.operands)
                    if (operand != invalid_node) operand = node_ids[operand];
                if (s.body != invalid_block) s.body = block_ids[s.body];
                if (s.else_body != invalid_block) s.else_body = block_ids[s.else_body];
            }
        }
        stats.dead_nodes_removed += f.nodes.size() - nodes.size();
        stats.dead_blocks_removed += f.blocks.size() - blocks.size();
        changed |=
            f.nodes.size() != nodes.size() || f.blocks.size() != blocks.size() || f.tile_dots.size() != dots.size();
        f.entry_block = block_ids[f.entry_block];
        changed |= private_allocations.size() != f.private_allocations.size();
        f.private_allocations = std::move(private_allocations);
        f.nodes = std::move(nodes);
        f.blocks = std::move(blocks);
        f.tile_dots = std::move(dots);
    }

  public:
    Optimizer(Function &function, OptimizationStatistics &statistics)
        : f{function}, stats{statistics}, writes(f.nodes.size()), initializers(f.nodes.size(), invalid_node),
          aliases(f.nodes.size()), visited(f.nodes.size()), pure_memo(f.nodes.size(), -1) {
        for (NodeId i = 0; i < aliases.size(); ++i) aliases[i] = i;
        // Unreferenced blocks may carry operands validate() does not check.
        // Count writes only in the structural entry tree, in block-id order.
        const auto reachable = runes::detail::structurally_reachable_blocks(f);
        for (const auto &b : f.blocks)
            if (b.id < reachable.size() && reachable[b.id])
                for (const auto &s : b.statements) {
                    if (s.kind == StatementKind::assign_local || s.kind == StatementKind::for_) ++writes[s.operands[0]];
                    if (s.kind == StatementKind::declare_local) initializers[s.operands[0]] = s.operands[1];
                }
    }
    bool run() {
        fold();
        for (auto init : initializers)
            if (init != invalid_node) {
                const auto kind = f.node(resolve(init)).kind;
                if (kind == NodeKind::constant || kind == NodeKind::local) ++stats.copy_candidates;
            }
        rewrite_block(f.entry_block);
        prune_dead_values();
        compact();
        return changed;
    }
};
} // namespace

StageMetrics measure(const Function &f) {
    StageMetrics result{.functions = 1,
                        .nodes = f.nodes.size(),
                        .blocks = f.blocks.size(),
                        .parameters = f.parameters.size(),
                        .private_allocations = f.private_allocations.size(),
                        .shared_allocations = f.shared_allocations.size()};
    for (const auto &n : f.nodes)
        if (n.kind == NodeKind::local) ++result.locals;
    for (const auto &b : f.blocks) result.statements += b.statements.size();
    for (const auto &a : f.private_allocations) result.private_bytes += a.element_type.size_bytes() * a.count;
    for (const auto &a : f.shared_allocations) result.shared_bytes += a.element_type.size_bytes() * a.count;
    return result;
}
std::expected<PreparedFunction, Error> prepare_function(std::shared_ptr<const Function> f,
                                                        OptimizationOptions options) try {
    if (!f)
        return std::unexpected(
            Error{.code = ErrorCode::invalid_program, .message = "IR preparation requires a function"});
    PreparedFunction result;
    result.diagnostics.optimization_enabled = options.enabled;
    result.diagnostics.expanded = measure(*f);
    auto begin = Clock::now();
    if (auto valid = validate(*f); !valid) return std::unexpected(valid.error());
    result.diagnostics.expanded_validation_ms = milliseconds(begin);
    f = lower_aggregates(f);
    if (options.enabled) {
        begin = Clock::now();
        auto optimized = std::make_shared<Function>(*f);
        const auto initial_metrics = measure(*optimized);
        const auto relative_budget = [&](std::size_t count) {
            const auto percentage = static_cast<std::uint64_t>(options.max_growth_percent);
            const auto limit = std::numeric_limits<std::size_t>::max();
            const auto whole = count / 100;
            const auto remainder = (count % 100) * percentage / 100;
            if (percentage && whole > (limit - remainder) / percentage) return limit;
            return static_cast<std::size_t>(whole * percentage + remainder);
        };
        const auto node_budget = std::min(options.max_added_nodes, relative_budget(initial_metrics.nodes));
        const auto statement_budget =
            std::min(options.max_added_statements, relative_budget(initial_metrics.statements));
        auto run_pass = [&](const char *name, unsigned iteration, auto &&run) {
            const auto prior = result.diagnostics.optimizations;
            OptimizationPassDiagnostics pass{.name = name, .iteration = iteration, .before = measure(*optimized)};
            const auto started = Clock::now();
            const auto changed = run();
            pass.elapsed_ms = milliseconds(started);
            pass.after = measure(*optimized);
            const auto &current = result.diagnostics.optimizations;
            pass.constants_folded = current.constants_folded - prior.constants_folded;
            pass.branches_removed = current.branches_removed - prior.branches_removed;
            pass.dead_nodes_removed = current.dead_nodes_removed - prior.dead_nodes_removed;
            pass.dead_statements_removed = current.dead_statements_removed - prior.dead_statements_removed;
            pass.expressions_reused = current.expressions_reused - prior.expressions_reused;
            pass.private_reads_forwarded = current.private_reads_forwarded - prior.private_reads_forwarded;
            pass.immutable_reads_reused = current.immutable_reads_reused - prior.immutable_reads_reused;
            result.diagnostics.optimization_passes.push_back(std::move(pass));
            return changed;
        };
        // Prune branches and unused values using only the original literals
        // before constructing flow environments. This does not expose new
        // immutable floating-point facts, which still require the preflight.
        run_pass("initial-constant-cfg-dce", 0,
                 [&] { return Optimizer{*optimized, result.diagnostics.optimizations}.run(); });
        // Recompute writes after branch pruning. Forward value propagation uses
        // statement-time environments and never rewrites a saved memory read.
        // Once inspection exhausts its budget, retain the conservative policy
        // for this preparation instead of repeating work that supplied no proof.
        bool retain_runtime_after_budget = false;
        detail::SpecializationWorkBudget specialization_work;
        for (unsigned iteration = 0; iteration < 4; ++iteration) {
            auto iteration_options = options;
            const auto &statistics = result.diagnostics.optimizations;
            iteration_options.max_added_nodes =
                node_budget - std::min(node_budget, statistics.specialization_nodes_added);
            iteration_options.max_added_statements =
                statement_budget - std::min(statement_budget, statistics.specialization_statements_added);
            iteration_options.max_growth_percent = 100;
            const auto flow_changed = run_pass("structured-dataflow", iteration, [&] {
                detail::StructuredDataflow flow{*optimized, result.diagnostics.optimizations, iteration_options,
                                                retain_runtime_after_budget, &specialization_work};
                const auto changed = flow.run();
                retain_runtime_after_budget |= flow.exposure_budget_exhausted();
                return changed;
            });
            const auto cfg_changed = run_pass("constant-cfg-dce", iteration, [&] {
                return Optimizer{*optimized, result.diagnostics.optimizations}.run();
            });
            if (!flow_changed && !cfg_changed) break;
        }
        result.diagnostics.optimization_ms = milliseconds(begin);
        begin = Clock::now();
        if (auto valid = validate(*optimized); !valid) {
            auto error = valid.error();
            error.generated_source = dump(*optimized);
            return std::unexpected(std::move(error));
        }
        result.diagnostics.optimized_validation_ms = milliseconds(begin);
        result.function = std::move(optimized);
    } else
        result.function = std::move(f);
    result.diagnostics.optimized = measure(*result.function);
    return result;
} catch (const detail::MemoEpochExhausted &) {
    return std::unexpected(
        Error{.code = ErrorCode::compilation_failed, .message = "shared preparation memo epoch limit exceeded"});
}
std::string dump_diagnostics(const PreparationDiagnostics &d) {
    std::ostringstream out;
    out << "IR preparation optimize=" << d.optimization_enabled << '\n';
    auto stage = [&](const char *name, const StageMetrics &m) {
        out << name << ": functions=" << m.functions << " nodes=" << m.nodes << " locals=" << m.locals
            << " blocks=" << m.blocks << " statements=" << m.statements << " parameters=" << m.parameters
            << " private=" << m.private_allocations << '/' << m.private_bytes << "B shared=" << m.shared_allocations
            << '/' << m.shared_bytes << "B\n";
    };
    stage("recorded", d.recorded);
    stage("expanded", d.expanded);
    stage("optimized", d.optimized);
    out << "milliseconds: record=" << d.recording_ms << " record_validate=" << d.record_validation_ms
        << " expand=" << d.expansion_ms << " finalization_validate=" << d.finalization_validation_ms
        << " expanded_validate=" << d.expanded_validation_ms << " optimize=" << d.optimization_ms
        << " optimized_validate=" << d.optimized_validation_ms << '\n';
    out << "optimizations: copy_candidates=" << d.optimizations.copy_candidates
        << " copies=" << d.optimizations.copies_propagated << " constants=" << d.optimizations.constants_folded
        << " branches=" << d.optimizations.branches_removed
        << " dead_statements=" << d.optimizations.dead_statements_removed
        << " dead_nodes=" << d.optimizations.dead_nodes_removed
        << " dead_blocks=" << d.optimizations.dead_blocks_removed << " reused=" << d.optimizations.expressions_reused
        << " table_components=" << d.optimizations.table_components_folded
        << " value_classes=" << d.optimizations.value_classes_specialized
        << " fact_bytes=" << d.optimizations.fact_bytes << " budget_fallbacks=" << d.optimizations.budget_fallbacks
        << " dataflow_iterations=" << d.optimizations.dataflow_iterations
        << " private_reads=" << d.optimizations.private_reads_forwarded
        << " immutable_reads=" << d.optimizations.immutable_reads_reused << '\n';
    for (const auto &pass : d.optimization_passes)
        out << "pass: " << pass.name << " iteration=" << pass.iteration << " milliseconds=" << pass.elapsed_ms
            << " nodes=" << pass.before.nodes << "->" << pass.after.nodes << " statements=" << pass.before.statements
            << "->" << pass.after.statements << " constants=" << pass.constants_folded
            << " branches=" << pass.branches_removed << " dead_nodes=" << pass.dead_nodes_removed
            << " dead_statements=" << pass.dead_statements_removed << " reused=" << pass.expressions_reused
            << " private_forwarded=" << pass.private_reads_forwarded
            << " immutable_reused=" << pass.immutable_reads_reused << '\n';
    for (const auto &fallback : d.optimizations.fallbacks)
        out << "fallback: " << fallback.reason << " count=" << fallback.count << '\n';
    for (const auto &s : d.expansion_sources)
        out << "source " << s.function << " hash=" << s.recorded_hash << " calls=" << s.invocations
            << " nodes=" << s.nodes << " statements=" << s.statements << " private=" << s.private_allocations << " at "
            << s.call_site.file << ':' << s.call_site.line << '\n';
    return out.str();
}
std::uint64_t preparation_cache_hash(const Function &f, bool optimize_ir, bool fast_math, std::uint64_t context) {
    auto hash = stable_hash(f);
    auto mix = [&](std::uint64_t value) { hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u); };
    mix(optimize_ir);
    mix(fast_math);
    mix(context);
    return hash;
}
} // namespace runes::ir
