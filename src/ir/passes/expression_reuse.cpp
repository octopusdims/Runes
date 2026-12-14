#include "pass.hpp"
#include "semantic_word_hash.hpp"
#include <unordered_map>

namespace runes::ir::detail {
namespace {
struct WorkLimit {};
struct DepthLimit {};
using Key = std::array<std::uint32_t, 16>;
struct KeyHash {
    std::size_t operator()(const Key &key) const noexcept { return semantic_word_hash(key); }
};

class ExpressionReuse {
    PassContext &context;
    Function &function;
    OptimizationOptions allowance;
    std::vector<std::uint32_t> values;
    std::unordered_map<Key, std::uint32_t, KeyHash> interned;
    struct Use {
        BlockId block;
        std::size_t statement;
        unsigned operand;
    };
    struct Candidate {
        NodeId expression;
        Use first;
        std::vector<Use> uses;
    };
    using Environment = std::unordered_map<std::uint32_t, std::shared_ptr<Candidate>>;
    std::vector<std::shared_ptr<Candidate>> chosen;
    bool growth_exhausted{};

    void charge(std::size_t amount = 1) {
        if (!context.work.charge(amount)) throw WorkLimit{};
    }
    static bool operation(NodeKind kind) {
        return kind == NodeKind::unary || kind == NodeKind::binary || kind == NodeKind::cast ||
               kind == NodeKind::bitcast || kind == NodeKind::construct || kind == NodeKind::extract ||
               kind == NodeKind::intrinsic;
    }
    std::uint32_t value(NodeId id, unsigned depth = 0) {
        if (id == invalid_node) return 0;
        charge();
        if (values[id] != ~0u) return values[id];
        if (depth > 256) throw DepthLimit{};
        auto &result = values[id];
        result = 0;
        const auto &node = function.node(id);
        if (node.type.is_aggregate()) return 0;
        switch (node.kind) {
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
            break;
        case NodeKind::unary:
        case NodeKind::binary:
        case NodeKind::cast:
        case NodeKind::bitcast:
        case NodeKind::construct:
        case NodeKind::extract:
        case NodeKind::intrinsic:
            if (node.kind == NodeKind::binary && node.type.is_integer() &&
                (node.binary == BinaryOp::divide || node.binary == BinaryOp::modulo))
                return 0;
            if (node.kind == NodeKind::cast && node.type.is_integer() &&
                function.node(node.operands[0]).type.scalar == ScalarKind::f32)
                return 0;
            break;
        default:
            // Memory reads can fail or observe writes. Atomic, trace and
            // collective results retain their existing statement identities.
            return 0;
        }
        Key key{};
        key[0] = static_cast<std::uint32_t>(node.kind);
        key[1] = static_cast<std::uint32_t>(node.type.scalar) | (node.type.lanes << 8u) | (node.type.columns << 16u);
        key[2] = node.kind == NodeKind::local ? node.id : node.index;
        key[3] = static_cast<std::uint32_t>(node.unary) | (static_cast<std::uint32_t>(node.binary) << 8u) |
                 (static_cast<std::uint32_t>(node.intrinsic) << 16u);
        std::copy(node.immediate.begin(), node.immediate.end(), key.begin() + 4);
        key[12] = node.immutable;
        for (unsigned i = 0; i < node.operands.size(); ++i) {
            if (node.operands[i] == invalid_node) continue;
            key[8 + i] = value(node.operands[i], depth + 1);
            if (!key[8 + i]) return 0;
        }
        auto [position, inserted] = interned.try_emplace(key, static_cast<std::uint32_t>(interned.size() + 1));
        return result = position->second;
    }
    void operand(Use use, Environment &environment) {
        const auto id = function.block(use.block).statements[use.statement].operands[use.operand];
        if (id == invalid_node || !operation(function.node(id).kind)) return;
        const auto key = value(id);
        if (!key) return;
        auto found = environment.find(key);
        if (found == environment.end()) {
            environment.emplace(key, std::make_shared<Candidate>(Candidate{id, use, {}}));
            return;
        }
        auto &candidate = *found->second;
        if (candidate.uses.empty()) {
            if (chosen.size() >= allowance.max_added_nodes || chosen.size() >= allowance.max_added_statements) {
                growth_exhausted = true;
                return;
            }
            candidate.uses.push_back(candidate.first);
            chosen.push_back(found->second);
        }
        candidate.uses.push_back(use);
    }
    bool block(BlockId id, Environment &environment, unsigned depth = 0) {
        if (id == invalid_block) return false;
        if (depth > 256) throw DepthLimit{};
        bool writes = false;
        const auto &statements = function.block(id).statements;
        for (std::size_t i = 0; i < statements.size(); ++i) {
            charge();
            const auto &statement = statements[i];
            switch (statement.kind) {
            case StatementKind::for_:
            case StatementKind::while_:
            case StatementKind::loop:
            case StatementKind::tile_dot: {
                // Loop conditions/end/step can execute repeatedly. A fresh
                // body environment cannot hoist their values out of the loop.
                Environment child;
                (void)block(statement.body, child, depth + 1);
                environment.clear();
                writes = true;
                continue;
            }
            case StatementKind::call: // May read private operands and write back references.
            case StatementKind::barrier:
            case StatementKind::break_:
            case StatementKind::continue_:
            case StatementKind::return_:
                environment.clear();
                writes = true;
                continue;
            default:
                break;
            }
            for (unsigned j = 0; j < statement.operands.size(); ++j) {
                if (j == 0 &&
                    (statement.kind == StatementKind::assign_local || statement.kind == StatementKind::declare_local))
                    continue;
                operand({id, i, j}, environment);
            }
            if (statement.kind == StatementKind::if_) {
                charge(environment.size() * 2);
                auto yes = environment, no = environment;
                const bool yes_writes = block(statement.body, yes, depth + 1);
                const bool no_writes = block(statement.else_body, no, depth + 1);
                if (yes_writes || no_writes) {
                    environment.clear();
                    writes = true;
                }
            }
            if (statement.kind == StatementKind::assign_local) {
                // Canonical expressions name local storage, so a write ends
                // every available expression from the preceding value state.
                environment.clear();
                writes = true;
            }
            if (statement.kind == StatementKind::expression && statement.operands[0] != invalid_node) {
                const auto kind = function.node(statement.operands[0]).kind;
                if (kind == NodeKind::subgroup_sum || kind == NodeKind::atomic_fetch_add) {
                    environment.clear();
                    writes = true;
                }
            }
        }
        return writes;
    }
    bool tree() {
        const auto &reachable = context.analyses.reachable_blocks(function);
        std::vector<unsigned> parents(function.blocks.size());
        for (const auto &block : function.blocks) {
            if (!reachable[block.id]) continue;
            for (const auto &statement : block.statements) {
                charge();
                for (const auto child : {statement.body, statement.else_body})
                    if (child != invalid_block && ++parents[child] != 1) return false;
            }
        }
        return true;
    }
    void commit() {
        struct Anchor {
            std::size_t position;
            Statement declaration;
        };
        std::vector<std::vector<Anchor>> anchors(function.blocks.size());
        for (const auto &candidate : chosen) {
            const auto local = static_cast<NodeId>(function.nodes.size());
            const auto source = function.node(candidate->expression);
            function.nodes.push_back({.id = local,
                                      .kind = NodeKind::local,
                                      .type = source.type,
                                      .immutable = true,
                                      .location = source.location});
            anchors[candidate->first.block].push_back(
                {candidate->first.statement,
                 {.kind = StatementKind::declare_local,
                  .operands = {local, candidate->expression, invalid_node, invalid_node},
                  .location = source.location}});
            for (const auto use : candidate->uses)
                function.block(use.block).statements[use.statement].operands[use.operand] = local;
            const auto saved = candidate->uses.size() - 1;
            context.statistics.regional_expressions_reused += saved;
            context.statistics.expressions_reused += saved;
        }
        for (auto &block : function.blocks) {
            auto &prefixes = anchors[block.id];
            if (prefixes.empty()) continue;
            std::stable_sort(prefixes.begin(), prefixes.end(),
                             [](const Anchor &a, const Anchor &b) { return a.position < b.position; });
            std::vector<Statement> result;
            result.reserve(block.statements.size() + prefixes.size());
            std::size_t next{};
            for (std::size_t i = 0; i < block.statements.size(); ++i) {
                while (next < prefixes.size() && prefixes[next].position == i)
                    result.push_back(std::move(prefixes[next++].declaration));
                result.push_back(std::move(block.statements[i]));
            }
            block.statements = std::move(result);
        }
        context.statistics.expression_nodes_added += chosen.size();
        context.statistics.expression_statements_added += chosen.size();
    }

  public:
    explicit ExpressionReuse(PassContext &ctx)
        : context{ctx}, function{ctx.function}, allowance{ctx.remaining_options()}, values(function.nodes.size(), ~0u) {
    }
    PassResult run() {
        if (!tree()) {
            context.fallback("expression-reuse-shared-region", false);
            return {};
        }
        Environment environment;
        (void)block(function.entry_block, environment);
        for (const auto &fn : function.module.functions) {
            Environment local;
            (void)block(fn.entry_block, local);
        }
        if (growth_exhausted) context.fallback("expression-reuse-growth-budget");
        commit();
        return {!chosen.empty(), growth_exhausted};
    }
};
} // namespace
PassResult reuse_expressions(PassContext &context) {
    try {
        return ExpressionReuse{context}.run();
    } catch (const WorkLimit &) {
        context.fallback("expression-reuse-work-budget");
        return {.budget_exhausted = true};
    } catch (const DepthLimit &) {
        context.fallback("expression-reuse-depth-limit", false);
        return {};
    }
}
} // namespace runes::ir::detail
