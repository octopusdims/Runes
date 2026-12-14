#pragma once

#include "optimization_budget.hpp"
#include "core/reachable_blocks.hpp"
#include "core/integer_folding.hpp"
#include "snapshot_map.hpp"
#include "epoch_memo.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <memory>
#include <deque>
#include <type_traits>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <array>
#include <unordered_map>
#include <unordered_set>
#include "semantic_word_hash.hpp"

namespace runes::ir::detail {

// This pass keeps structured IR and its statement-time snapshot semantics.
// Facts describe values, never permission to reevaluate a memory expression.
struct SpecializationWorkLimit {};
struct SpecializationDepthLimit {};

class StructuredDataflow {
    struct Column {
        std::uint32_t parameter{~0u};
        NodeId index{invalid_node};
        unsigned component{};
        bool operator==(const Column &) const = default;
    };
    struct Lane {
        std::optional<std::uint32_t> word;
        bool finite{}, ordered{};
        // Interval construction already rounds outward to FP32 endpoints.
        // Store those endpoints directly; arithmetic below still uses FP64.
        float lower{}, upper{};
        Column column;
        const std::vector<std::uint32_t> *integers{};
    };
    static_assert(std::is_trivially_copyable_v<Lane>);
    static std::span<const std::uint32_t> integer_domain(const Lane &lane) {
        if (lane.word) return {&*lane.word, 1};
        if (lane.integers) return *lane.integers;
        return {};
    }
    using Value = std::array<Lane, 4>;
    // Integer domains are immutable and cannot escape a preparation pass.
    // Stable arena storage avoids shared ownership on every lane copy.
    mutable std::deque<std::vector<std::uint32_t>> integer_domains;
    const std::vector<std::uint32_t> *store_domain(std::vector<std::uint32_t> values) const {
        integer_domains.emplace_back(std::move(values));
        return &integer_domains.back();
    }
    struct Entry {
        NodeId replacement{invalid_node};
        // This alias names an already materialized immutable snapshot. Unlike
        // replacement/value, it never substitutes a newly inferred literal.
        NodeId runtime_replacement{invalid_node};
        std::size_t facts{};
        // Facts retain their statement-time value until the path's numeric,
        // row or private-storage assumptions change. Origin versions remain
        // governed by the separate per-store transient memo epoch.
        std::uint64_t fact_context{};
        NodeId definition{invalid_node};
        std::uint32_t exposure{~0u};
        bool refined{};
    };
    struct Constraint {
        Column column;
        BinaryOp comparison;
        std::uint32_t word;
        bool truth;
    };
    // Structured children cannot outlive their enclosing environment. Keep
    // dominating facts there and store only changes made along the child path.
    // The parent stays unchanged until both arms have produced their merge.
    using SemanticKey = std::array<std::uint32_t, 16>;
    struct SemanticKeyHash {
        std::size_t operator()(const SemanticKey &key) const noexcept {
            static_assert(sizeof(SemanticKey) == 64);
#if defined(_MSVC_STL_VERSION)
            return semantic_word_hash(key);
#else
            return std::hash<std::string_view>{}(
                std::string_view{reinterpret_cast<const char *>(key.data()), sizeof(SemanticKey)});
#endif
        }
    };
    template <typename Key, typename T, typename Hash = std::hash<Key>> class PathMap {
        const PathMap *parent{};
        std::unordered_map<Key, T, Hash> entries;
        mutable std::unordered_map<Key, const T *, Hash> inherited;

      public:
        PathMap() = default;
        PathMap(const PathMap &other) : parent(&other) {}
        PathMap &operator=(const PathMap &other) {
            if (this != &other) {
                clear();
                parent = &other;
            }
            return *this;
        }
        const T *lookup(const Key &key) const {
            if (const auto found = entries.find(key); found != entries.end()) return &found->second;
            if (!parent) return nullptr;
            if (const auto found = inherited.find(key); found != inherited.end()) return found->second;
            const T *result = nullptr;
            for (auto map = parent; map; map = map->parent) {
                if (const auto found = map->entries.find(key); found != map->entries.end()) {
                    result = &found->second;
                    break;
                }
            }
            // Enclosing environments are unchanged while a child is queried;
            // their unordered-map elements also survive insertion/rehashing.
            inherited.emplace(key, result);
            return result;
        }
        bool contains(const Key &key) const { return lookup(key) != nullptr; }
        void emplace(const Key &key, const T &value) { entries.emplace(key, value); }
        void clear() {
            parent = nullptr;
            entries.clear();
            inherited.clear();
        }
    };
    struct Environment {
        SnapshotMap<Entry> locals;
        std::vector<Constraint> constraints;
        PathMap<SemanticKey, NodeId, SemanticKeyHash> expressions;
        PathMap<SemanticKey, NodeId, SemanticKeyHash> reads;
        std::unordered_map<NodeId, std::size_t> rows;
        std::map<std::pair<std::uint32_t, std::uint32_t>, NodeId> private_values;
        std::map<std::pair<std::uint32_t, std::uint32_t>, Value> private_facts;
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> private_origins;
        std::unordered_set<std::uint32_t> unknown_private;
        mutable std::uint64_t memo_epoch{}, fact_context{};

        void invalidate() { memo_epoch = fact_context = 0; }
        // A plain local store replaces that entry. Safe saved definitions do
        // not refer to mutable locals; their facts and immutable row indices
        // still describe the same snapshots under the same path assumptions.
        void invalidate_local_store() { memo_epoch = 0; }

        Environment() = default;
        Environment &operator=(const Environment &) = delete;
        // Memoized DAG evaluations are cheap to reconstruct for the new path
        // and are invalidated by its first store or constraint. Fork facts,
        // without copying this potentially entry-sized transient cache.
        Environment(const Environment &other)
            : locals(other.locals), constraints(other.constraints), expressions(other.expressions), reads(other.reads),
              rows(other.rows), private_values(other.private_values), private_facts(other.private_facts),
              private_origins(other.private_origins), unknown_private(other.unknown_private),
              fact_context(other.fact_context) {}
    };
    // Entries in path snapshots carry a small immutable handle. Pages
    // outlive every environment in this pass and never move their Values.
    // Index zero is exactly the default unknown Value.
    static constexpr std::size_t facts_per_page = 64;
    std::vector<std::unique_ptr<std::array<Value, facts_per_page>>> fact_pages;
    std::size_t fact_count{};
    const Value &facts(const Entry &entry) const {
        static const Value unknown{};
        if (!entry.facts) return unknown;
        const auto offset = entry.facts - 1;
        return (*fact_pages[offset / facts_per_page])[offset % facts_per_page];
    }
    std::size_t store_facts(Value value) {
        const auto empty = [](const Lane &lane) {
            return !lane.word && !lane.finite && !lane.ordered && std::bit_cast<std::uint32_t>(lane.lower) == 0 &&
                   std::bit_cast<std::uint32_t>(lane.upper) == 0 && lane.column == Column{} && !lane.integers;
        };
        if (std::all_of(value.begin(), value.end(), empty)) return 0;
        const auto offset = fact_count;
        if (offset % facts_per_page == 0) fact_pages.push_back(std::make_unique<std::array<Value, facts_per_page>>());
        (*fact_pages[offset / facts_per_page])[offset % facts_per_page] = std::move(value);
        return ++fact_count;
    }
    mutable EpochMemo<Value> value_memo;
    // Facts pages are immutable for the lifetime of this preparation. Once
    // current reaching definitions prove that a path cannot refine a value,
    // memoize the page reference rather than a four-component copy.
    mutable EpochMemo<const Value *> borrowed_value_memo;
    mutable EpochMemo<Value> literal_value_memo;
    mutable EpochMemo<std::uint32_t> origin_memo;
    mutable std::uint64_t next_memo_epoch{};
    std::uint64_t memo_epoch(const Environment &env) const {
        if (!env.memo_epoch) {
            if (!advance_memo_epoch(next_memo_epoch)) throw MemoEpochExhausted{};
            env.memo_epoch = next_memo_epoch;
        }
        return env.memo_epoch;
    }
    std::uint64_t fact_context(const Environment &env) const {
        if (!env.fact_context) {
            if (!advance_memo_epoch(next_memo_epoch)) throw MemoEpochExhausted{};
            env.fact_context = next_memo_epoch;
        }
        return env.fact_context;
    }
    // Keep reads visible to the host optimizer. Malformed IDs still use
    // the public accessor's checked error path; mutations use that API too.
    const Node &inspect_node(NodeId id) const {
        if (id >= f.nodes.size()) return std::as_const(f).node(id);
        return f.nodes[id];
    }
    Function &f;
    OptimizationStatistics &stats;
    // The pass may outlive a temporary configuration; facts still borrow
    // their immutable input table storage for this preparation.
    const OptimizationOptions options;
    std::vector<bool> mutable_locals;
    mutable std::vector<std::int8_t> pure_memo;
    std::unordered_map<std::uint32_t, const ImmutableBufferFacts *> tables;
    std::map<std::pair<Type, std::array<std::uint32_t, 4>>, NodeId> constants;
    std::unordered_map<SemanticKey, NodeId, SemanticKeyHash> invariants;
    std::size_t added_nodes{}, added_statements{};
    std::vector<unsigned> uses;
    std::vector<unsigned> demands;
    std::vector<std::pair<BlockId, BlockId>> guarded_regions;
    // A fact may be useful to prove a result without being safe to expose as
    // a shader literal: native compilers can evaluate a constant expression
    // with preserved denormals even when its runtime counterpart flushes.
    bool inspect_literal_exposure{};
    bool force_retain_runtime_{};
    bool runtime_only_{};
    SpecializationWorkBudget own_specialization_work;
    SpecializationWorkBudget *specialization_work{&own_specialization_work};
    bool specialization_analysis{};
    void charge_specialization_work() const {
        if (!specialization_analysis) return;
        if (specialization_work->exhausted || !specialization_work->charge()) {
            throw SpecializationWorkLimit{};
        }
    }
    std::size_t inspection_remaining{};
    mutable bool inspection_exhausted{};
    mutable std::unordered_set<NodeId> uncertain_float_expressions;
    struct Exposure {
        NodeId node{invalid_node};
        std::array<std::uint32_t, 4> inputs{~0u, ~0u, ~0u, ~0u};
        bool global{};
    };
    mutable std::vector<Exposure> exposures;
    mutable std::unordered_set<std::uint32_t> uncertain_origins;
    std::vector<bool> retain_runtime;
    // Successful reads from an integer allocation whose initial value and
    // every possible store are zero have that value at every statement.
    // This fact never removes an access or proves its dynamic index valid.
    std::vector<bool> uniform_private_zero;
    bool has_uniform_private_reads{};
    bool changed_{};

    std::uint32_t exposure(NodeId node, std::array<std::uint32_t, 4> inputs = {~0u, ~0u, ~0u, ~0u},
                           bool global = false) const {
        if (exposures.size() >= 1048576) {
            inspection_exhausted = true;
            return ~0u;
        }
        const auto result = static_cast<std::uint32_t>(exposures.size());
        exposures.push_back({node, inputs, global});
        return result;
    }
    std::uint32_t join_exposures(std::uint32_t a, std::uint32_t b) const {
        if (a == b || b == ~0u) return a;
        if (a == ~0u) return b;
        return exposure(invalid_node, {a, b, ~0u, ~0u});
    }
    std::uint32_t origin(NodeId id, const Environment &env, unsigned depth = 0) const;
    void uncertain(NodeId id, const Environment &env) const { uncertain_origins.insert(origin(id, env)); }

    void fallback(const char *reason, bool budget = true) {
        record_fallback(stats, reason, budget);
    }
    bool growth_allowed(std::size_t nodes, std::size_t statements) {
        if (nodes > remaining_growth(options.max_added_nodes, added_nodes)) {
            fallback("node-growth-budget");
            return false;
        }
        if (statements > remaining_growth(options.max_added_statements, added_statements)) {
            fallback("statement-growth-budget");
            return false;
        }
        return true;
    }
    static bool anchored(NodeKind kind) {
        return kind == NodeKind::atomic_fetch_add || kind == NodeKind::trace_closest ||
               kind == NodeKind::trace_occluded || kind == NodeKind::subgroup_sum;
    }
    static bool invariant(NodeKind kind) {
        return kind == NodeKind::dispatch_id || kind == NodeKind::dispatch_size || kind == NodeKind::thread_id ||
               kind == NodeKind::threadgroup_id || kind == NodeKind::threadgroup_size ||
               kind == NodeKind::subgroup_size || kind == NodeKind::subgroup_lane_id;
    }
    static bool subnormal(std::uint32_t word) { return (word & 0x7f800000u) == 0 && (word & 0x007fffffu) != 0; }
    static Lane literal(std::uint32_t word, ScalarKind type) {
        Lane result;
        // The shared pass cannot assume the device preserves denormals.
        // Keep explicit IR constants intact, but do not reason from their
        // host arithmetic value or replace a runtime read with that value.
        if (type == ScalarKind::f32 && subnormal(word)) return result;
        result.word = word;
        if (type == ScalarKind::f32) {
            const auto value = std::bit_cast<float>(word);
            result.finite = std::isfinite(value);
            result.ordered = !std::isnan(value);
            result.lower = result.upper = value;
        }
        return result;
    }
    static bool compare(std::uint32_t a, std::uint32_t b, ScalarKind type, BinaryOp op) {
        auto operation = [op](auto x, auto y) {
            switch (op) {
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
            default:
                return false;
            }
        };
        if (type == ScalarKind::bool_) return operation(a != 0, b != 0);
        if (type == ScalarKind::f32) return operation(std::bit_cast<float>(a), std::bit_cast<float>(b));
        if (type == ScalarKind::i32) return operation(std::bit_cast<std::int32_t>(a), std::bit_cast<std::int32_t>(b));
        return operation(a, b);
    }
    bool row_allowed(NodeId index, std::size_t row, const Environment &env) const {
        if (const auto fixed = env.rows.find(index); fixed != env.rows.end() && fixed->second != row) return false;
        for (const auto &constraint : env.constraints) {
            charge_specialization_work();
            if (constraint.column.index != index) continue;
            const auto found = tables.find(constraint.column.parameter);
            if (found == tables.end() || row >= found->second->count) continue;
            const auto &table = *found->second;
            const auto word = table.words[row * table.type.scalar_count() + constraint.column.component];
            const auto kind = component_layout(table.type, constraint.column.component).kind;
            // A floating comparison may observe this lane flushed to zero.
            if (kind == ScalarKind::f32 && subnormal(word)) continue;
            if (compare(word, constraint.word, kind, constraint.comparison) != constraint.truth) return false;
        }
        return true;
    }
    Lane column_value(Column column, const Environment &env) const;
    Value refresh(Value value, const Environment &env) const {
        for (auto &lane : value)
            if (lane.column.parameter != ~0u) lane = column_value(lane.column, env);
        return value;
    }
    static Lane interval(double lower, double upper);
    Lane binary_lane(BinaryOp op, const Lane &a, const Lane &b, ScalarKind input, ScalarKind output) const;
    mutable EpochMemo<bool> refinement_memo;
    // Classify the definitions reaching this snapshot, rather than every store
    // in the recorded function. Unknown runtime inputs cannot acquire a value
    // merely because another table column was constrained on this path.
    bool refinement_sensitive(NodeId id, const Environment &env, unsigned depth = 0) const;
    // Borrow only during recursion in the same const environment. All callers
    // outside evaluate_value keep owning copies before stores or child traversal.
    const Value &value(NodeId id, const Environment &env, unsigned depth = 0) const {
        static const Value empty{};
        if (runtime_only_ || id == invalid_node || depth > 256) return empty;
        const auto epoch = memo_epoch(env);
        if (const auto cached = borrowed_value_memo.lookup(id, epoch)) return **cached;
        if (const auto cached = value_memo.lookup(id, epoch)) return *cached;
        charge_specialization_work();
        const auto &node = inspect_node(id);
        if (!node.type.is_matrix() && node.kind == NodeKind::local) {
            if (const auto entry = env.locals.lookup(id)) {
                if (entry->fact_context == fact_context(env))
                    return *borrowed_value_memo.store(id, epoch, &facts(*entry));
                const bool reevaluate = !entry->refined && entry->definition != invalid_node &&
                                        (!env.constraints.empty() || !env.rows.empty()) &&
                                        refinement_sensitive(entry->definition, env);
                if (!reevaluate) {
                    const auto &known = facts(*entry);
                    if (std::all_of(known.begin(), known.end(),
                                    [](const Lane &lane) { return lane.column.parameter == ~0u; }))
                        return *borrowed_value_memo.store(id, epoch, &known);
                }
            }
        } else if (!node.type.is_matrix() && node.kind == NodeKind::constant) {
            const auto *literal = literal_value_memo.lookup(id, 1);
            if (!literal)
                literal =
                    &literal_value_memo.compute(id, 1, [&](Value &result) { evaluate_value(id, env, depth, result); });
            return *borrowed_value_memo.store(id, epoch, literal);
        }
        return value_memo.compute(id, epoch, [&](Value &result) { evaluate_value(id, env, depth, result); });
    }
    void evaluate_value(NodeId id, const Environment &env, unsigned depth, Value &result) const;
    std::optional<std::array<std::uint32_t, 4>> exact(const Node &n, const Value &v) const {
        if (n.type.is_matrix()) return {};
        std::array<std::uint32_t, 4> words{};
        for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
            if (!v[lane].word) return {};
            words[lane] = *v[lane].word;
        }
        return words;
    }
    NodeId append(Node n) {
        const bool retained = n.id < retain_runtime.size() && retain_runtime[n.id];
        n.id = static_cast<NodeId>(f.nodes.size());
        f.nodes.push_back(std::move(n));
        mutable_locals.push_back(false);
        pure_memo.push_back(-1);
        retain_runtime.push_back(retained);
        return f.nodes.back().id;
    }
    NodeId constant(Type type, std::array<std::uint32_t, 4> words, const SourceLocation &where) {
        const auto key = std::pair{type, words};
        if (const auto found = constants.find(key); found != constants.end()) return found->second;
        const auto id = append(Node{.kind = NodeKind::constant, .type = type, .immediate = words, .location = where});
        constants.emplace(key, id);
        return id;
    }
    bool safe(NodeId id, unsigned depth = 0) const {
        if (id == invalid_node) return true;
        if (depth > 256) return false;
        if (pure_memo[id] != -1) return pure_memo[id] != 0;
        const auto result = evaluate_safe(id, depth);
        pure_memo[id] = result;
        return result;
    }
    bool evaluate_safe(NodeId id, unsigned depth) const;
    SemanticKey key(const Node &n) const;
    std::optional<NodeId> project(NodeId source, unsigned component, const Environment &env);
    NodeId rewrite_runtime(NodeId id, const Environment &env, std::unordered_map<NodeId, NodeId> &memo,
                           unsigned depth = 0);
    NodeId rewrite(NodeId id, Environment &env, std::unordered_map<NodeId, NodeId> &memo, unsigned depth = 0);
    void constrain(NodeId predicate, bool truth, Environment &env, unsigned depth = 0);
    std::span<const NodeId> writebacks(const CallSite &site) const {
        return std::span<const NodeId>{site.arguments}.subspan(f.module.functions[site.function].value_count);
    }
    void collect_writes(BlockId block, std::unordered_set<NodeId> &written) const;
    struct ObservedColumn {
        Column column;
        NodeId snapshot;
        unsigned lane;
    };
    void columns(NodeId id, const Environment &env, std::vector<ObservedColumn> &out, std::unordered_set<NodeId> &seen,
                 unsigned depth = 0) const;
    bool zero_exponent(NodeId source, const Environment &env) const;
    // A finite value class is derived from the table contents, independently of
    // material tags or renderer formulas. The guard tests observed values, never
    // enumerates material IDs, and the generic expression remains the else arm.
    bool specialize(BlockId parent, Statement &s, Environment &env, std::vector<Statement> &following);
    bool specialize_value_class(BlockId parent, Statement &s, Environment &env, std::vector<Statement> &following);
    bool unroll(const Statement &loop, const Environment &env, std::vector<Statement> &expanded);
    Lane join_lane(const Lane &a, const Lane &b) const;
    static bool same_lane(const Lane &a, const Lane &b);
    void seed_induction_domain(const Statement &s, const Environment &env, Environment &child);
    // These snapshots own abstract state only. In particular, no parent-linked
    // expression/read cache may escape the stack frame which created it.
    std::unique_ptr<Environment> inspection_snapshot(const Environment &source);
    void inspection_copy_private(Environment &target, const Environment &source);
    void inspection_join(Environment &target, const Environment &left, const Environment &right,
                         const std::unordered_set<NodeId> &written);
    void inspection_take(Environment &target, const Environment &source, const std::unordered_set<NodeId> &written);
    struct InspectionExits {
        const Environment &scope;
        const std::unordered_set<NodeId> &written;
        std::unique_ptr<Environment> breaks, continues;
    };
    void inspection_accumulate(std::unique_ptr<Environment> &target, const Environment &source,
                               const Environment &scope, const std::unordered_set<NodeId> &written);
    void inspection_forget_private(Environment &env);
    // A predicate may have been snapshotted before a mutable local changed.
    // Follow recorded provenance, and refine a local only while its current
    // definition is exactly the one consumed by that comparison.
    void inspection_integer_edge(std::uint32_t predicate_origin, bool truth, Environment &env,
                                 std::unordered_set<NodeId> &refined, unsigned depth = 0);
    void inspection_constrain(NodeId predicate, bool truth, Environment &env, std::unordered_set<NodeId> &refined);

    bool inspect_block(BlockId id, Environment &env, InspectionExits *exits);
    // Summarize a canonical unsigned counter before replaying the loop lattice.
    // This supplies possible header values, including the final failed test;
    // it neither removes a trip nor substitutes a literal into shader code.
    void seed_bounded_loop_header(const Statement &loop, const Environment &env,
                                  std::unordered_map<NodeId, Value> &header);

    bool inspect_loop(const Statement &loop, Environment &env);

    void abstract_block(BlockId id, Environment &env, bool &exit_hazard);
    void loop_fixed_point(const Statement &loop, Environment &env, const std::unordered_set<NodeId> &written);
    void block(BlockId id, Environment &env);
    void sink_guard_dependencies();
    void scalarize_private();

  public:
    // Internal handles and the owned work ledger refer to this pass.
    StructuredDataflow(const StructuredDataflow &) = delete;
    StructuredDataflow &operator=(const StructuredDataflow &) = delete;
    StructuredDataflow(StructuredDataflow &&) = delete;
    StructuredDataflow &operator=(StructuredDataflow &&) = delete;
    StructuredDataflow(Function &function, OptimizationStatistics &statistics, const OptimizationOptions &configuration,
                       bool force_retain_runtime = false, SpecializationWorkBudget *work = nullptr)
        : f(function), stats(statistics), options(configuration), mutable_locals(f.nodes.size()),
          pure_memo(f.nodes.size(), -1), force_retain_runtime_(force_retain_runtime), retain_runtime(f.nodes.size()) {
        if (work) specialization_work = work;
        const auto reachable = runes::detail::structurally_reachable_blocks(f);
        // Device functions receive values or local references. Private
        // addresses never escape the entry's frame. Inspect all
        // structurally reachable writes, including loop backedges and either
        // arm, once per pass. Unknown/nonzero writes reject the entire fact;
        // a later write of zero cannot restore it. Initial storage is zero.
        uniform_private_zero.resize(f.private_allocations.size());
        for (std::size_t i = 0; i < f.private_allocations.size(); ++i) {
            const auto type = f.private_allocations[i].element_type;
            uniform_private_zero[i] =
                !type.is_matrix() &&
                (type.scalar == ScalarKind::u32 || type.scalar == ScalarKind::i32 || type.scalar == ScalarKind::bool_);
        }
        for (const auto &body : f.blocks)
            if (reachable[body.id])
                for (const auto &s : body.statements) {
                    if (s.kind == StatementKind::private_write && uniform_private_zero[s.index]) {
                        const auto &stored = inspect_node(s.operands[1]);
                        uniform_private_zero[s.index] =
                            stored.kind == NodeKind::constant &&
                            std::all_of(stored.immediate.begin(), stored.immediate.begin() + stored.type.lanes,
                                        [](std::uint32_t word) { return word == 0; });
                    } else if (s.kind == StatementKind::tile_dot) {
                        // Native tile lowering bypasses scalar fallback writes.
                        uniform_private_zero[f.tile_dots[s.index].private_output] = false;
                    }
                }
        demands.resize(f.nodes.size());
        auto demand = [&](NodeId id, unsigned mask) {
            if (id != invalid_node && inspect_node(id).kind == NodeKind::local && inspect_node(id).type.is_vector())
                demands[id] |= mask & ((1u << inspect_node(id).type.lanes) - 1u);
        };
        std::vector<bool> seen(f.nodes.size());
        std::vector<NodeId> pending;
        for (const auto &b : f.blocks)
            if (reachable[b.id])
                for (const auto &s : b.statements) {
                    if (s.kind == StatementKind::call) {
                        const auto &site = f.module.calls[s.index];
                        for (const auto id : writebacks(site)) mutable_locals[id] = true;
                        for (const auto id : site.arguments) {
                            demand(id, 15u);
                            pending.push_back(id);
                        }
                    }
                    for (unsigned i = 0; i < s.operands.size(); ++i)
                        if (i != 0 ||
                            (s.kind != StatementKind::declare_local && s.kind != StatementKind::assign_local)) {
                            demand(s.operands[i], 15u);
                            if (s.operands[i] != invalid_node) pending.push_back(s.operands[i]);
                        }
                }
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            if (seen[id]) continue;
            seen[id] = true;
            const auto &n = inspect_node(id);
            if (n.kind == NodeKind::private_read && uniform_private_zero[n.index]) has_uniform_private_reads = true;
            if (n.kind == NodeKind::extract && inspect_node(n.operands[0]).type.is_vector())
                demand(n.operands[0], 1u << n.index);
            else
                for (auto operand : n.operands) demand(operand, 15u);
            for (auto operand : n.operands)
                if (operand != invalid_node) pending.push_back(operand);
        }
        for (const auto &b : f.blocks)
            if (reachable[b.id])
                for (const auto &s : b.statements)
                    if (s.kind == StatementKind::assign_local || s.kind == StatementKind::for_)
                        mutable_locals[s.operands[0]] = true;
        for (const auto &n : f.nodes)
            if (n.kind == NodeKind::constant) constants.try_emplace(std::pair{n.type, n.immediate}, n.id);
        for (const auto &n : f.nodes)
            if (invariant(n.kind)) invariants.try_emplace(key(n), n.id);
        std::size_t used = 0;
        for (const auto &table : options.immutable_buffers) {
            if (table.parameter_index >= f.parameters.size() || !table.count || !table.type.scalar_count() ||
                table.type.is_matrix() || table.type != f.parameters[table.parameter_index].element_type ||
                f.parameters[table.parameter_index].access != ResourceAccess::read ||
                table.count > std::numeric_limits<std::size_t>::max() / table.type.scalar_count() ||
                table.words.size() != table.count * table.type.scalar_count()) {
                fallback("invalid-immutable-facts", false);
                continue;
            }
            if (table.words.size() > (options.immutable_fact_bytes - used) / sizeof(std::uint32_t)) {
                fallback("immutable-fact-budget");
                continue;
            }
            tables.emplace(table.parameter_index, &table);
            used += table.words.size() * sizeof(std::uint32_t);
        }
        stats.fact_bytes = std::max(stats.fact_bytes, used);
    }
    bool exposure_budget_exhausted() const noexcept { return inspection_exhausted; }
    bool run();
};

} // namespace runes::ir::detail
