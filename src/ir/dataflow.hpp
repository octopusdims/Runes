#pragma once

#include <runes/ir/pipeline.hpp>
#include "reachable_blocks.hpp"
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
#include <string>
#include <string_view>
#include <array>
#include <unordered_map>
#include <unordered_set>
#include "semantic_word_hash.hpp"

namespace runes::ir::detail {

// This pass keeps structured IR and its statement-time snapshot semantics.
// Facts describe values, never permission to reevaluate a memory expression.
struct SpecializationWorkBudget {
    static constexpr std::size_t default_limit = 1048576;
    std::size_t remaining{default_limit};
    bool exhausted{};
};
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
        if (specialization_work->exhausted || !specialization_work->remaining) {
            specialization_work->exhausted = true;
            throw SpecializationWorkLimit{};
        }
        --specialization_work->remaining;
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
    std::uint32_t origin(NodeId id, const Environment &env, unsigned depth = 0) const {
        if (id == invalid_node) return ~0u;
        const auto epoch = memo_epoch(env);
        if (const auto found = origin_memo.lookup(id, epoch)) return *found;
        const auto &n = inspect_node(id);
        if (n.kind == NodeKind::constant || invariant(n.kind)) return ~0u;
        if (n.kind == NodeKind::local) {
            if (const auto entry = env.locals.lookup(id); entry && entry->exposure != ~0u) return entry->exposure;
            return origin_memo.store(id, epoch, exposure(id, {~0u, ~0u, ~0u, ~0u}, true));
        }
        if (depth > 256 || anchored(n.kind))
            return origin_memo.store(id, epoch, exposure(id, {~0u, ~0u, ~0u, ~0u}, true));
        std::array<std::uint32_t, 4> inputs;
        for (unsigned i = 0; i < inputs.size(); ++i) inputs[i] = origin(n.operands[i], env, depth + 1);
        bool global = false;
        if (n.kind == NodeKind::private_read) {
            const auto index = value(n.operands[0], env)[0].word;
            if (index && *index < f.private_allocations[n.index].count) {
                if (const auto found = env.private_origins.find({n.index, *index}); found != env.private_origins.end())
                    inputs[1] = found->second;
                else
                    global = env.unknown_private.contains(n.index);
            } else
                global = true;
        }
        return origin_memo.store(id, epoch, exposure(id, inputs, global));
    }
    void uncertain(NodeId id, const Environment &env) const { uncertain_origins.insert(origin(id, env)); }

    void fallback(const char *reason, bool budget = true) {
        if (budget) ++stats.budget_fallbacks;
        const auto found = std::find_if(stats.fallbacks.begin(), stats.fallbacks.end(),
                                        [&](const auto &entry) { return entry.reason == reason; });
        if (found != stats.fallbacks.end())
            ++found->count;
        else
            stats.fallbacks.push_back({reason, 1});
    }
    bool growth_allowed(std::size_t nodes, std::size_t statements) {
        if (nodes > options.max_added_nodes - added_nodes) {
            fallback("node-growth-budget");
            return false;
        }
        if (statements > options.max_added_statements - added_statements) {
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
    Lane column_value(Column column, const Environment &env) const {
        Lane result;
        result.column = column;
        const auto found = tables.find(column.parameter);
        if (found == tables.end()) return result;
        const auto &table = *found->second;
        const auto kind = component_layout(table.type, column.component).kind;
        std::optional<std::uint32_t> fixed_index;
        if (column.index < f.nodes.size() && inspect_node(column.index).kind == NodeKind::constant)
            fixed_index = inspect_node(column.index).immediate[0];
        const auto indices = value(column.index, env);
        if (indices[0].word) fixed_index = indices[0].word;
        const auto domain = indices[0].integers;
        bool first = true, same = true;
        std::uint32_t common{};
        result.finite = kind == ScalarKind::f32;
        result.ordered = result.finite;
        std::vector<std::uint32_t> integer_values;
        bool bounded_integer = kind == ScalarKind::i32 || kind == ScalarKind::u32 || kind == ScalarKind::bool_;
        // Intersect the original range with each independently known index.
        // Conflicting or out-of-bounds singleton evidence proves no value.
        // The original read anchor and every domain/constraint check remain.
        std::size_t begin = 0, end = table.count;
        auto restrict_to = [&](std::size_t row) {
            if (row < begin || row >= end) {
                begin = end = 0;
                return;
            }
            begin = row;
            end = row + 1; // row < table.count prevents overflow.
        };
        if (fixed_index) restrict_to(*fixed_index);
        if (const auto row = env.rows.find(column.index); row != env.rows.end()) restrict_to(row->second);
        for (std::size_t row = begin; row < end; ++row) {
            charge_specialization_work();
            if ((fixed_index && row != *fixed_index) ||
                (domain && !std::binary_search(domain->begin(), domain->end(), static_cast<std::uint32_t>(row))) ||
                !row_allowed(column.index, row, env))
                continue;
            const auto word = table.words[row * table.type.scalar_count() + column.component];
            if (kind == ScalarKind::f32 && subnormal(word)) return Lane{.column = column};
            const auto value = literal(word, kind);
            if (first) {
                common = word;
                result.lower = value.lower;
                result.upper = value.upper;
            } else {
                same &= word == common;
                result.lower = std::min(result.lower, value.lower);
                result.upper = std::max(result.upper, value.upper);
            }
            result.finite &= value.finite;
            result.ordered &= value.ordered;
            if (bounded_integer &&
                std::find(integer_values.begin(), integer_values.end(), word) == integer_values.end()) {
                if (integer_values.size() == 64) {
                    bounded_integer = false;
                    integer_values.clear();
                } else
                    integer_values.push_back(word);
            }
            first = false;
        }
        if (!first && same) result.word = common;
        if (first) result.finite = result.ordered = false; // An invalid index proves no value.
        if (!first && bounded_integer && !same) {
            std::sort(integer_values.begin(), integer_values.end());
            result.integers = store_domain(std::move(integer_values));
        }
        return result;
    }
    Value refresh(Value value, const Environment &env) const {
        for (auto &lane : value)
            if (lane.column.parameter != ~0u) lane = column_value(lane.column, env);
        return value;
    }
    static Lane interval(double lower, double upper) {
        Lane result;
        constexpr auto limit = static_cast<double>(std::numeric_limits<float>::max());
        if (std::isnan(lower) || std::isnan(upper) || lower > upper) return result;
        result.finite = lower >= -limit && upper <= limit;
        result.ordered = true;
        // Enclose the rounding of every FP32 result. Preserve exact zero bounds,
        // which allow exp(+/-0) without guessing the product's zero sign.
        auto lo = static_cast<float>(lower), hi = static_cast<float>(upper);
        if (static_cast<double>(lo) > lower) lo = std::nextafter(lo, -std::numeric_limits<float>::infinity());
        if (static_cast<double>(hi) < upper) hi = std::nextafter(hi, std::numeric_limits<float>::infinity());
        // A subnormal result may instead become zero before the next
        // operation. Unknown is conservative across preserve/flush devices.
        if (subnormal(std::bit_cast<std::uint32_t>(lo)) || subnormal(std::bit_cast<std::uint32_t>(hi))) return {};
        result.lower = lo;
        result.upper = hi;
        return result;
    }
    Lane binary_lane(BinaryOp op, const Lane &a, const Lane &b, ScalarKind input, ScalarKind output) const {
        Lane result;
        if (input == ScalarKind::u32 || input == ScalarKind::i32 || input == ScalarKind::bool_) {
            const auto lhs = a.word ? std::vector<std::uint32_t>{*a.word}
                                    : (a.integers ? *a.integers : std::vector<std::uint32_t>{});
            const auto rhs = b.word ? std::vector<std::uint32_t>{*b.word}
                                    : (b.integers ? *b.integers : std::vector<std::uint32_t>{});
            if (lhs.empty() || rhs.empty() || lhs.size() * rhs.size() > 256) return result;
            std::vector<std::uint32_t> outputs;
            for (auto x : lhs)
                for (auto y : rhs) {
                    std::uint32_t value{};
                    switch (op) {
                    case BinaryOp::add:
                        value = x + y;
                        break;
                    case BinaryOp::subtract:
                        value = x - y;
                        break;
                    case BinaryOp::multiply:
                        value = x * y;
                        break;
                    case BinaryOp::bit_and:
                        value = x & y;
                        break;
                    case BinaryOp::bit_or:
                        value = x | y;
                        break;
                    case BinaryOp::bit_xor:
                        value = x ^ y;
                        break;
                    case BinaryOp::logical_and:
                        value = x != 0 && y != 0;
                        break;
                    case BinaryOp::logical_or:
                        value = x != 0 || y != 0;
                        break;
                    case BinaryOp::shift_left:
                        value = x << (y & 31u);
                        break;
                    case BinaryOp::shift_right:
                        value = x >> (y & 31u);
                        break;
                    case BinaryOp::divide:
                    case BinaryOp::modulo:
                        if (!y || (input == ScalarKind::i32 && x == 0x80000000u && y == 0xffffffffu)) return {};
                        if (input == ScalarKind::i32) {
                            const auto sx = std::bit_cast<std::int32_t>(x), sy = std::bit_cast<std::int32_t>(y);
                            value = std::bit_cast<std::uint32_t>(op == BinaryOp::divide ? sx / sy : sx % sy);
                        } else
                            value = op == BinaryOp::divide ? x / y : x % y;
                        break;
                    default:
                        value = compare(x, y, input, op);
                        break;
                    }
                    if (std::find(outputs.begin(), outputs.end(), value) == outputs.end()) {
                        if (outputs.size() == 64) return {};
                        outputs.push_back(value);
                    }
                }
            if (outputs.size() == 1) return literal(outputs.front(), output);
            std::sort(outputs.begin(), outputs.end());
            result.integers = store_domain(std::move(outputs));
            return result;
        }
        if (output == ScalarKind::bool_ && a.word && b.word && op >= BinaryOp::equal && op <= BinaryOp::greater_equal)
            return literal(compare(*a.word, *b.word, input, op), output);
        if (input != ScalarKind::f32) return result;
        if ((a.finite && b.finite) || (op == BinaryOp::divide && a.finite && b.ordered)) {
            switch (op) {
            case BinaryOp::add:
                result = interval(static_cast<double>(a.lower) + b.lower, static_cast<double>(a.upper) + b.upper);
                break;
            case BinaryOp::subtract:
                result = interval(static_cast<double>(a.lower) - b.upper, static_cast<double>(a.upper) - b.lower);
                break;
            case BinaryOp::multiply: {
                const std::array values{static_cast<double>(a.lower) * b.lower, static_cast<double>(a.lower) * b.upper,
                                        static_cast<double>(a.upper) * b.lower, static_cast<double>(a.upper) * b.upper};
                result = interval(*std::min_element(values.begin(), values.end()),
                                  *std::max_element(values.begin(), values.end()));
                break;
            }
            case BinaryOp::divide:
                if (b.lower > 0 || b.upper < 0) {
                    const std::array values{
                        static_cast<double>(a.lower) / b.lower, static_cast<double>(a.lower) / b.upper,
                        static_cast<double>(a.upper) / b.lower, static_cast<double>(a.upper) / b.upper};
                    result = interval(*std::min_element(values.begin(), values.end()),
                                      *std::max_element(values.begin(), values.end()));
                }
                break;
            default:
                break;
            }
        }
        // Only exact, finite arithmetic is folded in the portable strict pass.
        // This does not evaluate transcendental functions with the host libm.
        if (a.word && b.word && a.finite && b.finite) {
            const double x = std::bit_cast<float>(*a.word), y = std::bit_cast<float>(*b.word);
            double exact = std::numeric_limits<double>::quiet_NaN();
            switch (op) {
            case BinaryOp::add:
                exact = x + y;
                break;
            case BinaryOp::subtract:
                exact = x - y;
                break;
            case BinaryOp::multiply:
                exact = x * y;
                break;
            case BinaryOp::divide:
                if (y != 0) exact = x / y;
                break;
            default:
                break;
            }
            const auto rounded = static_cast<float>(exact);
            if (std::isfinite(exact) && exact == static_cast<double>(rounded))
                result = literal(std::bit_cast<std::uint32_t>(rounded), ScalarKind::f32);
        }
        return result;
    }
    mutable EpochMemo<bool> refinement_memo;
    // Classify the definitions reaching this snapshot, rather than every store
    // in the recorded function. Unknown runtime inputs cannot acquire a value
    // merely because another table column was constrained on this path.
    bool refinement_sensitive(NodeId id, const Environment &env, unsigned depth = 0) const {
        if (id == invalid_node) return false;
        if (depth > 256) return true;
        const auto epoch = memo_epoch(env);
        if (const auto found = refinement_memo.lookup(id, epoch)) return *found;
        const auto &node = inspect_node(id);
        bool result = false;
        if (node.kind == NodeKind::local) {
            if (const auto entry = env.locals.lookup(id))
                result = entry->refined ||
                         (entry->definition != invalid_node ? refinement_sensitive(entry->definition, env, depth + 1)
                                                            : entry->facts != 0);
        } else if (node.kind == NodeKind::buffer_read && tables.contains(node.index)) {
            result = true;
        } else if (node.kind != NodeKind::constant) {
            for (auto operand : node.operands)
                if (refinement_sensitive(operand, env, depth + 1)) {
                    result = true;
                    break;
                }
        }
        return refinement_memo.store(id, epoch, result);
    }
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
    void evaluate_value(NodeId id, const Environment &env, unsigned depth, Value &result) const {
        result = {};
        if (id == invalid_node || depth > 256) return;
        const auto &n = inspect_node(id);
        if (n.type.is_matrix()) return;
        if (n.kind == NodeKind::local) {
            if (const auto it = env.locals.lookup(id)) {
                if (!it->refined && (!env.constraints.empty() || !env.rows.empty()) && it->definition != invalid_node &&
                    refinement_sensitive(it->definition, env)) {
                    result = value(it->definition, env, depth + 1);
                    return;
                }
                result = refresh(facts(*it), env);
                return;
            }
        } else if (n.kind == NodeKind::constant) {
            for (unsigned lane = 0; lane < n.type.lanes; ++lane)
                result[lane] = literal(n.immediate[lane], n.type.scalar);
        } else if (n.kind == NodeKind::buffer_read && tables.contains(n.index) && safe(n.operands[0])) {
            for (unsigned lane = 0; lane < n.type.lanes; ++lane)
                result[lane] = column_value({n.index, n.operands[0], n.immediate[1] + lane}, env);
        } else if (n.kind == NodeKind::private_read && uniform_private_zero[n.index]) {
            // A successful read has a zero value, but evaluating its index can
            // still consume a floating expression whose runtime form matters.
            if (inspect_literal_exposure) (void)value(n.operands[0], env, depth + 1);
            for (unsigned lane = 0; lane < n.type.lanes; ++lane) result[lane] = literal(0, n.type.scalar);
        } else if (inspect_literal_exposure && n.kind == NodeKind::private_read) {
            const auto index = value(n.operands[0], env, depth + 1)[0].word;
            if (index && *index < f.private_allocations[n.index].count) {
                if (const auto found = env.private_facts.find({n.index, *index}); found != env.private_facts.end()) {
                    result = found->second;
                    return;
                }
                if (!env.unknown_private.contains(n.index)) {
                    for (unsigned lane = 0; lane < n.type.lanes; ++lane) result[lane] = literal(0, n.type.scalar);
                    return;
                }
            }
            // A later bounded unroll can expose writes which this conservative
            // loop summary cannot transfer. Retain their runtime sources too.
            if (n.type.scalar == ScalarKind::f32) uncertain(id, env);
        } else if (n.kind == NodeKind::construct) {
            for (unsigned lane = 0; lane < n.type.lanes; ++lane)
                result[lane] = value(n.operands[lane], env, depth + 1)[0];
        } else if (n.kind == NodeKind::extract) {
            result[0] = value(n.operands[0], env, depth + 1)[n.index];
        } else if (n.kind == NodeKind::bitcast) {
            const auto &input = value(n.operands[0], env, depth + 1);
            for (unsigned lane = 0; lane < n.type.lanes; ++lane)
                if (input[lane].word) result[lane] = literal(*input[lane].word, n.type.scalar);
        } else if (n.kind == NodeKind::unary && n.type.scalar == ScalarKind::f32 && n.unary == UnaryOp::negate) {
            const auto &input = value(n.operands[0], env, depth + 1);
            for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
                if (input[lane].word)
                    result[lane] = literal(*input[lane].word ^ 0x80000000u, ScalarKind::f32);
                else if (input[lane].ordered)
                    result[lane] = interval(-input[lane].upper, -input[lane].lower);
            }
        } else if (n.kind == NodeKind::binary) {
            const auto &a = value(n.operands[0], env, depth + 1), &b = value(n.operands[1], env, depth + 1);
            const auto input = inspect_node(n.operands[0]).type.scalar;
            for (unsigned lane = 0; lane < n.type.lanes; ++lane)
                result[lane] = binary_lane(n.binary, a[lane], b[lane], input, n.type.scalar);
            if (inspect_literal_exposure && n.type.scalar == ScalarKind::f32) {
                constexpr auto minimum = static_cast<double>(std::numeric_limits<float>::min());
                for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
                    const auto &out = result[lane];
                    const bool uncertain_constant = a[lane].word && b[lane].word && !out.word;
                    const bool lost_range = a[lane].finite && b[lane].finite && !out.ordered;
                    const bool touches_denormal = out.ordered && ((out.lower < minimum && out.upper > 0) ||
                                                                  (out.lower < 0 && out.upper > -minimum));
                    if (uncertain_constant || lost_range || touches_denormal) uncertain(id, env);
                }
            }
        } else if (n.kind == NodeKind::intrinsic) {
            const auto &a = value(n.operands[0], env, depth + 1);
            const auto &b = value(n.operands[1], env, depth + 1);
            for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
                if (n.intrinsic == IntrinsicOp::exp && a[lane].finite && a[lane].lower == 0 && a[lane].upper == 0)
                    result[lane] = literal(0x3f800000u, ScalarKind::f32);
                else if (n.intrinsic == IntrinsicOp::isfinite && a[lane].finite)
                    result[lane] = literal(1u, ScalarKind::bool_);
                else if ((n.intrinsic == IntrinsicOp::ordered_min || n.intrinsic == IntrinsicOp::ordered_max) &&
                         a[lane].ordered && b[lane].ordered) {
                    const bool minimum = n.intrinsic == IntrinsicOp::ordered_min;
                    result[lane] = interval(
                        minimum ? std::min(a[lane].lower, b[lane].lower) : std::max(a[lane].lower, b[lane].lower),
                        minimum ? std::min(a[lane].upper, b[lane].upper) : std::max(a[lane].upper, b[lane].upper));
                    if (a[lane].word && b[lane].word)
                        result[lane] = compare(*b[lane].word, *a[lane].word, ScalarKind::f32,
                                               minimum ? BinaryOp::less : BinaryOp::greater)
                                           ? b[lane]
                                           : a[lane];
                }
            }
            if (inspect_literal_exposure && n.type.scalar == ScalarKind::f32)
                for (unsigned lane = 0; lane < n.type.lanes; ++lane) {
                    bool known_inputs = true;
                    for (unsigned operand = 0; operand < intrinsic_arity(n.intrinsic); ++operand)
                        known_inputs &= value(n.operands[operand], env, depth + 1)[lane].word.has_value();
                    if (known_inputs && !result[lane].word) uncertain(id, env);
                }
        } else if (inspect_literal_exposure) {
            // Effectful roots still consume ordinary floating expressions.
            for (auto operand : n.operands) (void)value(operand, env, depth + 1);
        }
        if (inspect_literal_exposure && n.type.scalar == ScalarKind::f32 &&
            (n.kind == NodeKind::cast || n.kind == NodeKind::bitcast))
            for (unsigned lane = 0; lane < n.type.lanes; ++lane)
                if (!result[lane].word) {
                    // Integer propagation or unrolling can make this conversion
                    // static later. Its unknown floating result cannot establish
                    // that exposing the subsequent consumption chain is safe.
                    uncertain(id, env);
                    break;
                }
        return;
    }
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
    bool evaluate_safe(NodeId id, unsigned depth) const {
        const auto &n = inspect_node(id);
        switch (n.kind) {
        case NodeKind::local:
            return !mutable_locals[id];
        case NodeKind::constant:
            return true;
        case NodeKind::dispatch_id:
        case NodeKind::dispatch_size:
        case NodeKind::thread_id:
        case NodeKind::threadgroup_id:
        case NodeKind::threadgroup_size:
            return true;
        case NodeKind::unary:
        case NodeKind::binary:
        case NodeKind::cast:
        case NodeKind::bitcast:
        case NodeKind::construct:
        case NodeKind::extract:
        case NodeKind::intrinsic:
            if (n.kind == NodeKind::binary && n.type.is_integer() &&
                (n.binary == BinaryOp::divide || n.binary == BinaryOp::modulo))
                return false;
            if (n.kind == NodeKind::cast && n.type.is_integer() &&
                inspect_node(n.operands[0]).type.scalar == ScalarKind::f32)
                return false;
            return std::all_of(n.operands.begin(), n.operands.end(),
                               [&](NodeId operand) { return safe(operand, depth + 1); });
        default:
            return false;
        }
    }
    SemanticKey key(const Node &n) const {
        static_assert(std::tuple_size_v<decltype(n.operands)> == 4);
        static_assert(std::tuple_size_v<decltype(n.immediate)> == 4);
        return {static_cast<unsigned>(n.kind),
                static_cast<unsigned>(n.type.scalar),
                n.type.lanes,
                n.type.columns,
                static_cast<unsigned>(n.unary),
                static_cast<unsigned>(n.binary),
                static_cast<unsigned>(n.intrinsic),
                n.index,
                n.operands[0],
                n.operands[1],
                n.operands[2],
                n.operands[3],
                n.immediate[0],
                n.immediate[1],
                n.immediate[2],
                n.immediate[3]};
    }
    std::optional<NodeId> project(NodeId source, unsigned component, const Environment &env) {
        if (inspect_node(source).kind != NodeKind::local || source >= demands.size() ||
            demands[source] == ((1u << inspect_node(source).type.lanes) - 1u))
            return {};
        auto definition = [&](NodeId id) {
            for (unsigned depth = 0; depth < 32 && inspect_node(id).kind == NodeKind::local && !mutable_locals[id];
                 ++depth) {
                const auto entry = env.locals.lookup(id);
                if (!entry || entry->definition == invalid_node) break;
                id = entry->definition;
            }
            return id;
        };
        const auto root = definition(source);
        const auto kind = inspect_node(root).kind;
        if (root == source || !safe(root) ||
            (kind != NodeKind::construct && kind != NodeKind::unary && kind != NodeKind::binary &&
             kind != NodeKind::intrinsic && kind != NodeKind::cast && kind != NodeKind::bitcast))
            return {};
        const auto before = f.nodes.size();
        const auto capacity = std::min<std::size_t>(32, options.max_added_nodes - added_nodes);
        std::map<std::pair<NodeId, unsigned>, NodeId> projected;
        std::function<std::optional<NodeId>(NodeId, unsigned, unsigned)> lane =
            [&](NodeId id, unsigned index, unsigned depth) -> std::optional<NodeId> {
            if (depth > 32 || f.nodes.size() - before >= capacity) return {};
            const auto key = std::pair{id, index};
            if (const auto found = projected.find(key); found != projected.end()) return found->second;
            const auto resolved = definition(id);
            auto n = inspect_node(resolved);
            if (n.type.is_scalar()) return resolved;
            if (n.kind == NodeKind::construct && n.type.is_vector()) return n.operands[index];
            NodeId result;
            if (n.kind == NodeKind::constant) {
                n.type.lanes = 1;
                n.immediate = {n.immediate[index], 0, 0, 0};
                result = append(n);
            } else if (safe(resolved) && !n.type.is_matrix() &&
                       (n.kind == NodeKind::unary || n.kind == NodeKind::binary || n.kind == NodeKind::intrinsic ||
                        n.kind == NodeKind::cast || n.kind == NodeKind::bitcast)) {
                n.type.lanes = 1;
                for (auto &operand : n.operands)
                    if (operand != invalid_node) {
                        const auto scalar = lane(operand, index, depth + 1);
                        if (!scalar) return {};
                        operand = *scalar;
                    }
                result = append(n);
            } else {
                const auto type = Type{inspect_node(id).type.scalar};
                result = append(Node{.kind = NodeKind::extract,
                                     .type = type,
                                     .operands = {id, invalid_node, invalid_node, invalid_node},
                                     .index = index});
            }
            return projected[key] = result;
        };
        const auto result = lane(source, component, 0);
        const auto growth = f.nodes.size() - before;
        if (!result || growth > capacity) {
            f.nodes.resize(before);
            mutable_locals.resize(before);
            pure_memo.resize(before);
            retain_runtime.resize(before);
            fallback("demand-projection-budget");
            return {};
        }
        added_nodes += growth;
        stats.specialization_nodes_added += growth;
        changed_ = true;
        return result;
    }
    NodeId rewrite_runtime(NodeId id, const Environment &env, std::unordered_map<NodeId, NodeId> &memo,
                           unsigned depth = 0) {
        if (id == invalid_node || depth > 256) return id;
        if (const auto found = memo.find(id); found != memo.end()) return found->second;
        auto node = inspect_node(id);
        if (anchored(node.kind)) return memo[id] = id;
        if (node.kind == NodeKind::local) {
            const auto entry = env.locals.lookup(id);
            return memo[id] = entry && entry->runtime_replacement != invalid_node ? entry->runtime_replacement : id;
        }
        if (node.kind == NodeKind::constant) return memo[id] = constant(node.type, node.immediate, node.location);
        if (invariant(node.kind)) return memo[id] = invariants.at(key(node));
        bool different = false;
        for (auto &operand : node.operands) {
            const auto replacement = rewrite_runtime(operand, env, memo, depth + 1);
            different |= replacement != operand;
            operand = replacement;
        }
        if (!different) return memo[id] = id;
        const auto replacement = append(std::move(node));
        retain_runtime[replacement] = true;
        return memo[id] = replacement;
    }
    NodeId rewrite(NodeId id, Environment &env, std::unordered_map<NodeId, NodeId> &memo, unsigned depth = 0) {
        if (id == invalid_node || depth > 256) return id;
        if (const auto found = memo.find(id); found != memo.end()) return found->second;
        auto n = inspect_node(id);
        // These IDs name results materialized by an expression statement.
        // Cloning them at a later use would create an unanchored second effect.
        if (anchored(n.kind)) return memo[id] = id;
        if (n.kind == NodeKind::constant) {
            const auto canonical = constant(n.type, n.immediate, n.location);
            changed_ |= canonical != id;
            return memo[id] = canonical;
        }
        if (retain_runtime[id]) {
            // Keep the complete floating consumption chain dynamic, while
            // permitting reuse of an identical, dominating runtime snapshot.
            // A separate memo prevents an unprotected sibling's literal fold
            // from leaking into this protected traversal.
            std::unordered_map<NodeId, NodeId> runtime_memo;
            return memo[id] = rewrite_runtime(id, env, runtime_memo, depth);
        }
        if (invariant(n.kind)) return memo[id] = invariants.at(key(n));
        if (n.kind == NodeKind::local) {
            const auto known = value(id, env);
            if (const auto words = exact(n, known)) {
                const auto replacement = constant(n.type, *words, n.location);
                if (replacement != id) {
                    changed_ = true;
                    for (unsigned lane = 0; lane < n.type.lanes; ++lane)
                        stats.table_components_folded += known[lane].column.parameter != ~0u;
                }
                return memo[id] = replacement;
            }
            if (const auto found = env.locals.lookup(id); found && found->replacement != invalid_node)
                return memo[id] = found->replacement;
            return memo[id] = id;
        }
        bool different = false;
        for (auto &operand : n.operands) {
            const auto replacement = rewrite(operand, env, memo, depth + 1);
            different |= replacement != operand;
            operand = replacement;
        }
        auto rewritten = different ? append(n) : id;
        if (different) changed_ = true;
        if (n.kind == NodeKind::extract && inspect_node(n.operands[0]).type.is_vector())
            if (const auto scalar = project(n.operands[0], n.index, env))
                return memo[id] = rewrite(*scalar, env, memo, depth + 1);
        if (n.kind == NodeKind::private_read && !n.type.is_matrix() &&
            inspect_node(n.operands[0]).kind == NodeKind::constant) {
            const auto index = inspect_node(n.operands[0]).immediate[0];
            if (index < f.private_allocations[n.index].count) {
                const auto stored = env.private_values.find({n.index, index});
                if (stored != env.private_values.end()) {
                    ++stats.private_reads_forwarded;
                    changed_ = true;
                    return memo[id] = stored->second;
                }
                if (!env.unknown_private.contains(n.index)) {
                    ++stats.private_reads_forwarded;
                    changed_ = true;
                    return memo[id] = constant(n.type, {}, n.location);
                }
            }
        }
        if (n.kind != NodeKind::constant && safe(rewritten)) {
            const auto known = value(rewritten, env);
            if (const auto words = exact(n, known)) {
                ++stats.constants_folded;
                changed_ = true;
                rewritten = constant(n.type, *words, n.location);
            }
        }
        return memo[id] = rewritten;
    }
    void constrain(NodeId predicate, bool truth, Environment &env, unsigned depth = 0) {
        if (runtime_only_) return;
        if (depth > 64) return;
        const auto &n = inspect_node(predicate);
        if (n.kind == NodeKind::local) {
            if (const auto found = env.locals.lookup(predicate); found && found->definition != invalid_node)
                constrain(found->definition, truth, env, depth + 1);
            return;
        }
        if (n.kind == NodeKind::binary && n.binary == BinaryOp::logical_and && truth) {
            constrain(n.operands[0], true, env, depth + 1);
            constrain(n.operands[1], true, env, depth + 1);
            return;
        }
        if (n.kind != NodeKind::binary || n.binary < BinaryOp::equal || n.binary > BinaryOp::greater_equal) return;
        const auto a = value(n.operands[0], env)[0], b = value(n.operands[1], env)[0];
        if (a.column.parameter != ~0u && b.word) env.constraints.push_back({a.column, n.binary, *b.word, truth});
        env.invalidate();
        // A true ordered floating comparison excludes NaN, but does not exclude
        // infinity. Keeping infinite endpoints lets 1/max(x,c) prove a finite
        // range without making a global finite-math assumption.
        if (truth && b.word && inspect_node(n.operands[0]).type == type_of<float>() &&
            inspect_node(n.operands[0]).kind == NodeKind::local) {
            const auto bound = std::bit_cast<float>(*b.word);
            if (!std::isfinite(bound)) return;
            auto &entry = env.locals[n.operands[0]];
            entry.refined = true;
            auto updated = facts(entry);
            auto &lane = updated[0];
            double lower = lane.ordered ? lane.lower : -std::numeric_limits<double>::infinity();
            double upper = lane.ordered ? lane.upper : std::numeric_limits<double>::infinity();
            if (n.binary == BinaryOp::greater || n.binary == BinaryOp::greater_equal)
                lower = std::max(lower, static_cast<double>(bound));
            else if (n.binary == BinaryOp::less || n.binary == BinaryOp::less_equal)
                upper = std::min(upper, static_cast<double>(bound));
            else if (n.binary == BinaryOp::equal)
                lower = upper = bound;
            else
                return;
            const auto column = lane.column;
            lane = interval(lower, upper);
            lane.column = column;
            entry.facts = store_facts(std::move(updated));
        }
    }
    void collect_writes(BlockId block, std::unordered_set<NodeId> &written) const {
        for (const auto &s : f.block(block).statements) {
            if (s.kind == StatementKind::assign_local || s.kind == StatementKind::for_) written.insert(s.operands[0]);
            if (s.body != invalid_block) collect_writes(s.body, written);
            if (s.else_body != invalid_block) collect_writes(s.else_body, written);
        }
    }
    struct ObservedColumn {
        Column column;
        NodeId snapshot;
        unsigned lane;
    };
    void columns(NodeId id, const Environment &env, std::vector<ObservedColumn> &out, std::unordered_set<NodeId> &seen,
                 unsigned depth = 0) const {
        if (id == invalid_node) return;
        if (depth > 256) throw SpecializationDepthLimit{};
        charge_specialization_work();
        if (!seen.insert(id).second) return;
        const auto &n = inspect_node(id);
        if (n.kind == NodeKind::local) {
            const auto known = value(id, env);
            bool direct = false;
            for (unsigned lane = 0; lane < n.type.lanes && lane < 4; ++lane)
                if (known[lane].column.parameter != ~0u) {
                    const auto column = known[lane].column;
                    if (std::none_of(out.begin(), out.end(), [&](const auto &x) {
                            charge_specialization_work();
                            return x.column == column;
                        }))
                        out.push_back({column, id, lane});
                    direct = true;
                }
            if (direct) return;
            if (const auto found = env.locals.lookup(id); found && found->definition != invalid_node)
                columns(found->definition, env, out, seen, depth + 1);
            return;
        }
        for (auto operand : n.operands) columns(operand, env, out, seen, depth + 1);
    }
    bool zero_exponent(NodeId source, const Environment &env) const {
        const auto n = inspect_node(source);
        const auto known = value(n.operands[0], env);
        for (unsigned lane = 0; lane < n.type.lanes; ++lane)
            if (!known[lane].finite || known[lane].lower != 0 || known[lane].upper != 0) return false;
        return true;
    }
    // A finite value class is derived from the table contents, independently of
    // material tags or renderer formulas. The guard tests observed values, never
    // enumerates material IDs, and the generic expression remains the else arm.
    bool specialize(BlockId parent, Statement &s, Environment &env, std::vector<Statement> &following) {
        if (s.kind != StatementKind::declare_local || s.operands[1] == invalid_node) return false;
        if (retain_runtime[s.operands[0]] || retain_runtime[s.operands[1]]) return false;
        const auto &node = inspect_node(s.operands[1]);
        if (node.kind != NodeKind::intrinsic || node.intrinsic != IntrinsicOp::exp || node.type.is_matrix())
            return false;
        // This rule currently produces one proven body plus the generic arm.
        // A larger per-region allowance does not duplicate equivalent bodies.
        const auto max_specializations_per_region = options.max_specializations_per_region;
        if (!max_specializations_per_region) {
            fallback("specializations-per-region-budget");
            return false;
        }
        if (specialization_work->exhausted) {
            fallback("specialization-analysis-work-budget");
            return false;
        }
        struct Reset {
            bool &active;
            ~Reset() { active = false; }
        } reset{specialization_analysis};
        specialization_analysis = true;
        try {
            charge_specialization_work();
            return specialize_value_class(parent, s, env, following);
        } catch (const SpecializationDepthLimit &) {
            fallback("specialization-analysis-depth-budget");
            return false;
        } catch (const SpecializationWorkLimit &) {
            // All charges precede IR mutation and growth-accounting commits.
            // Discard this proof; the original expression and read anchors stay.
            fallback("specialization-analysis-work-budget");
            return false;
        }
    }
    bool specialize_value_class(BlockId parent, Statement &s, Environment &env, std::vector<Statement> &following) {
        const auto source = s.operands[1];
        const auto n = inspect_node(source);
        std::vector<ObservedColumn> observed;
        std::unordered_set<NodeId> seen;
        columns(n.operands[0], env, observed, seen);
        if (observed.empty()) return false;
        const auto index = observed.front().column.index;
        if (std::any_of(observed.begin(), observed.end(), [&](const auto &c) { return c.column.index != index; })) {
            fallback("independent-table-indices", false);
            return false;
        }
        std::size_t count = std::numeric_limits<std::size_t>::max();
        for (const auto &c : observed) {
            charge_specialization_work();
            count = std::min(count, tables.at(c.column.parameter)->count);
        }
        std::vector<std::size_t> accepted;
        std::size_t applicable = 0;
        auto row_env = env;
        for (std::size_t row = 0; row < count; ++row)
            if ((charge_specialization_work(), row_allowed(index, row, env))) {
                ++applicable;
                row_env.rows[index] = row;
                row_env.invalidate();
                if (zero_exponent(source, row_env)) accepted.push_back(row);
            }
        if (accepted.empty()) {
            fallback("finite-zero-proof-unavailable", false);
            return false;
        }
        if (accepted.size() == applicable) {
            std::array<std::uint32_t, 4> words{};
            std::fill_n(words.begin(), n.type.lanes, 0x3f800000u);
            s.operands[1] = constant(n.type, words, n.location);
            ++stats.constants_folded;
            changed_ = true;
            return false;
        }
        struct Test {
            ObservedColumn observed;
            BinaryOp comparison;
            std::uint32_t word;
        };
        std::vector<Test> tests;
        for (const auto &c : observed) {
            charge_specialization_work();
            const auto &table = *tables.at(c.column.parameter);
            const auto kind = component_layout(table.type, c.column.component).kind;
            auto word_at = [&](std::size_t row) {
                return table.words[row * table.type.scalar_count() + c.column.component];
            };
            const auto first = word_at(accepted.front());
            const bool same = std::all_of(accepted.begin(), accepted.end(), [&](auto row) {
                charge_specialization_work();
                return compare(word_at(row), first, kind, BinaryOp::equal);
            });
            if (same)
                tests.push_back({c, BinaryOp::equal, first});
            else if (kind == ScalarKind::f32) {
                float lower = std::numeric_limits<float>::infinity(), upper = -lower;
                for (auto row : accepted) {
                    charge_specialization_work();
                    const auto v = std::bit_cast<float>(word_at(row));
                    lower = std::min(lower, v);
                    upper = std::max(upper, v);
                }
                if (std::isfinite(lower) && std::isfinite(upper)) {
                    tests.push_back({c, BinaryOp::greater_equal, std::bit_cast<std::uint32_t>(lower)});
                    tests.push_back({c, BinaryOp::less_equal, std::bit_cast<std::uint32_t>(upper)});
                }
            }
        }
        if (tests.empty()) return false;
        // An interval hull must not admit a row whose expression was not proven
        // equivalent; correlation alone cannot justify a rectangular value guard.
        for (std::size_t row = 0; row < count; ++row)
            if ((charge_specialization_work(), row_allowed(index, row, env))) {
                bool matches = true;
                for (const auto &test : tests) {
                    charge_specialization_work();
                    const auto &table = *tables.at(test.observed.column.parameter);
                    const auto kind = component_layout(table.type, test.observed.column.component).kind;
                    const auto word = table.words[row * table.type.scalar_count() + test.observed.column.component];
                    // Do not prove that a guard excludes a row by comparing
                    // a host-preserved subnormal against a runtime value.
                    matches &=
                        (kind == ScalarKind::f32 && subnormal(word)) || compare(word, test.word, kind, test.comparison);
                }
                if (matches && !std::binary_search(accepted.begin(), accepted.end(), row)) {
                    fallback("value-class-guard-not-exact", false);
                    return false;
                }
            }
        const auto nodes_needed = tests.size() * 4 + 1;
        const std::size_t statements_needed = 4;
        if (!growth_allowed(nodes_needed, statements_needed)) return false;
        NodeId predicate = invalid_node;
        for (const auto &test : tests) {
            const auto snapshot = test.observed.snapshot;
            auto operand = snapshot;
            const auto type = Type{inspect_node(snapshot).type.scalar};
            if (inspect_node(snapshot).type.lanes > 1)
                operand = append(Node{.kind = NodeKind::extract,
                                      .type = type,
                                      .operands = {snapshot, invalid_node, invalid_node, invalid_node},
                                      .index = test.observed.lane});
            const auto literal = constant(type, {test.word, 0, 0, 0}, n.location);
            const auto condition = append(Node{.kind = NodeKind::binary,
                                               .type = type_of<bool>(),
                                               .operands = {operand, literal, invalid_node, invalid_node},
                                               .binary = test.comparison});
            predicate = predicate == invalid_node
                            ? condition
                            : append(Node{.kind = NodeKind::binary,
                                          .type = type_of<bool>(),
                                          .operands = {predicate, condition, invalid_node, invalid_node},
                                          .binary = BinaryOp::logical_and});
        }
        // Snapshot aliases created by this traversal can increase a declaration's
        // use count. Sink only in a subsequent pass with recomputed uses; the
        // guarded transcendental itself is already confined to this arm.
        std::vector<Statement> otherwise;
        const auto target = s.operands[0];
        otherwise.push_back(Statement{.kind = StatementKind::assign_local,
                                      .operands = {target, source, invalid_node, invalid_node},
                                      .location = s.location});
        const auto else_id = static_cast<BlockId>(f.blocks.size());
        f.blocks.push_back(Block{.id = else_id, .statements = std::move(otherwise)});
        std::array<std::uint32_t, 4> ones{};
        std::fill_n(ones.begin(), n.type.lanes, 0x3f800000u);
        s.operands[1] = constant(n.type, ones, n.location);
        const auto condition = append(Node{.kind = NodeKind::unary,
                                           .type = type_of<bool>(),
                                           .operands = {predicate, invalid_node, invalid_node, invalid_node},
                                           .unary = UnaryOp::logical_not});
        following.push_back(Statement{.kind = StatementKind::if_,
                                      .operands = {condition, invalid_node, invalid_node, invalid_node},
                                      .body = else_id,
                                      .location = s.location});
        guarded_regions.emplace_back(parent, else_id);
        mutable_locals[target] = true;
        // This internal slot now receives the guarded fallback before any
        // consumer runs. It is no longer a single immutable IR definition.
        f.node(target).immutable = false;
        // Existing pure trees may refer to this formerly immutable snapshot.
        std::fill(pure_memo.begin(), pure_memo.end(), -1);
        // A conditional store is intentionally unknown after the merge.
        env.locals.erase(target);
        ++stats.value_classes_specialized;
        added_nodes += nodes_needed;
        added_statements += statements_needed;
        changed_ = true;
        stats.specialization_nodes_added += nodes_needed;
        stats.specialization_statements_added += statements_needed;
        return true;
    }
    bool unroll(const Statement &loop, const Environment &env, std::vector<Statement> &expanded) {
        // No inferred zero-trip deletion when the fallback no longer computes
        // values. Keep the original loop, including its evaluation and effects.
        if (runtime_only_) return false;
        if (loop.kind != StatementKind::for_ || inspect_node(loop.operands[0]).type != type_of<std::uint32_t>() ||
            !safe(loop.operands[1]) || !safe(loop.operands[2]) || !safe(loop.operands[3]))
            return false;
        const auto begin = value(loop.operands[1], env)[0].word, end = value(loop.operands[2], env)[0].word,
                   step = value(loop.operands[3], env)[0].word;
        if (!begin || !end || !step || !*step) return false;
        const auto trips = *end > *begin ? (static_cast<std::uint64_t>(*end) - *begin + *step - 1) / *step : 0;
        if (trips > 8 || static_cast<std::uint64_t>(*begin) + trips * *step > std::numeric_limits<std::uint32_t>::max())
            return false;
        if (!trips) {
            changed_ = true;
            return true;
        }
        // Replacing a protected induction value with an iteration literal can
        // expose its floating consumers to native constant evaluation.
        if (retain_runtime[loop.operands[0]]) return false;
        std::unordered_set<NodeId> nodes, locals;
        std::size_t statements = 0;
        bool eligible = true, beneficial = false;
        std::function<void(NodeId)> visit_node = [&](NodeId id) {
            if (id == invalid_node || !nodes.insert(id).second) return;
            const auto &n = inspect_node(id);
            if (anchored(n.kind)) eligible = false;
            if (n.kind == NodeKind::private_read || (n.kind == NodeKind::buffer_read && tables.contains(n.index)))
                beneficial = true;
            if (n.kind == NodeKind::local || n.kind == NodeKind::constant) return;
            for (auto operand : n.operands) visit_node(operand);
        };
        std::function<void(BlockId)> inspect = [&](BlockId id) {
            for (const auto &s : f.block(id).statements) {
                ++statements;
                if (s.kind == StatementKind::for_ || s.kind == StatementKind::while_ || s.kind == StatementKind::loop ||
                    s.kind == StatementKind::break_ || s.kind == StatementKind::continue_ ||
                    s.kind == StatementKind::return_ || s.kind == StatementKind::barrier ||
                    s.kind == StatementKind::tile_dot)
                    eligible = false;
                if (s.kind == StatementKind::assign_local && s.operands[0] == loop.operands[0]) eligible = false;
                if (s.kind == StatementKind::declare_local) locals.insert(s.operands[0]);
                if (s.kind == StatementKind::private_write) beneficial = true;
                for (auto operand : s.operands) visit_node(operand);
                if (s.body != invalid_block) inspect(s.body);
                if (s.else_body != invalid_block) inspect(s.else_body);
            }
        };
        inspect(loop.body);
        if (!eligible || (!beneficial && trips)) return false;
        const auto node_cost = (nodes.size() + 1) * trips, statement_cost = statements * trips;
        if (!growth_allowed(node_cost, statement_cost)) return false;
        for (std::uint64_t iteration = 0; iteration < trips; ++iteration) {
            std::unordered_map<NodeId, NodeId> remap;
            remap[loop.operands[0]] =
                constant(type_of<std::uint32_t>(), {static_cast<std::uint32_t>(*begin + iteration * *step), 0, 0, 0},
                         loop.location);
            std::vector<NodeId> ordered_locals(locals.begin(), locals.end());
            std::sort(ordered_locals.begin(), ordered_locals.end());
            for (auto local : ordered_locals) {
                auto copy = inspect_node(local);
                copy.id = invalid_node;
                const auto replacement = append(copy);
                mutable_locals[replacement] = mutable_locals[local];
                retain_runtime[replacement] = retain_runtime[local];
                remap[local] = replacement;
            }
            std::function<NodeId(NodeId)> clone = [&](NodeId id) -> NodeId {
                if (id == invalid_node) return id;
                if (const auto found = remap.find(id); found != remap.end()) return found->second;
                auto n = inspect_node(id);
                if (n.kind == NodeKind::local || n.kind == NodeKind::constant) return id;
                for (auto &operand : n.operands) operand = clone(operand);
                return remap[id] = append(n);
            };
            std::function<std::vector<Statement>(BlockId)> clone_block = [&](BlockId id) {
                auto body = f.block(id).statements;
                for (auto &s : body) {
                    for (auto &operand : s.operands) operand = clone(operand);
                    for (auto *child : {&s.body, &s.else_body})
                        if (*child != invalid_block) {
                            auto copied = clone_block(*child);
                            *child = static_cast<BlockId>(f.blocks.size());
                            f.blocks.push_back(Block{.id = *child, .statements = std::move(copied)});
                        }
                }
                return body;
            };
            auto body = clone_block(loop.body);
            expanded.insert(expanded.end(), body.begin(), body.end());
        }
        added_nodes += node_cost;
        added_statements += statement_cost;
        stats.specialization_nodes_added += node_cost;
        stats.specialization_statements_added += statement_cost;
        changed_ = true;
        return true;
    }
    Lane join_lane(const Lane &a, const Lane &b) const {
        if (a.word && b.word && a.word == b.word) {
            auto result = a;
            result.column = {};
            return result;
        }
        Lane result;
        if (a.ordered && b.ordered) result = interval(std::min(a.lower, b.lower), std::max(a.upper, b.upper));
        const auto left = a.word       ? std::vector<std::uint32_t>{*a.word}
                          : a.integers ? *a.integers
                                       : std::vector<std::uint32_t>{};
        const auto right = b.word       ? std::vector<std::uint32_t>{*b.word}
                           : b.integers ? *b.integers
                                        : std::vector<std::uint32_t>{};
        if (!left.empty() && !right.empty()) {
            auto combined = left;
            combined.insert(combined.end(), right.begin(), right.end());
            std::sort(combined.begin(), combined.end());
            combined.erase(std::unique(combined.begin(), combined.end()), combined.end());
            if (combined.size() <= 64) result.integers = store_domain(std::move(combined));
        }
        return result;
    }
    static bool same_lane(const Lane &a, const Lane &b) {
        return a.word == b.word && a.finite == b.finite && a.ordered == b.ordered &&
               (!a.ordered || (a.lower == b.lower && a.upper == b.upper)) &&
               ((!a.integers && !b.integers) || (a.integers && b.integers && *a.integers == *b.integers));
    }
    void seed_induction_domain(const Statement &s, const Environment &env, Environment &child) {
        if (runtime_only_) return;
        if (s.kind == StatementKind::for_ && inspect_node(s.operands[0]).type == type_of<std::uint32_t>()) {
            const auto begin = value(s.operands[1], env)[0], end = value(s.operands[2], env)[0],
                       step = value(s.operands[3], env)[0];
            const auto maximum = end.word                                 ? end.word
                                 : end.integers && !end.integers->empty() ? std::optional{end.integers->back()}
                                                                          : std::nullopt;
            if (begin.word && maximum && step.word && *step.word && *maximum > *begin.word &&
                (static_cast<std::uint64_t>(*maximum) - *begin.word + *step.word - 1) / *step.word <= 64 &&
                static_cast<std::uint64_t>(*begin.word) +
                        ((static_cast<std::uint64_t>(*maximum) - *begin.word + *step.word - 1) / *step.word) *
                            *step.word <=
                    std::numeric_limits<std::uint32_t>::max()) {
                std::vector<std::uint32_t> domain;
                for (std::uint64_t index = *begin.word; index < *maximum; index += *step.word)
                    domain.push_back(static_cast<std::uint32_t>(index));
                auto &entry = child.locals[s.operands[0]];
                auto updated = facts(entry);
                updated[0].integers = store_domain(std::move(domain));
                entry.facts = store_facts(std::move(updated));
            }
        }
    }
    // These snapshots own abstract state only. In particular, no parent-linked
    // expression/read cache may escape the stack frame which created it.
    std::unique_ptr<Environment> inspection_snapshot(const Environment &source) {
        auto result = std::make_unique<Environment>();
        result->locals = source.locals;
        result->constraints = source.constraints;
        result->rows = source.rows;
        result->private_facts = source.private_facts;
        result->private_origins = source.private_origins;
        result->unknown_private = source.unknown_private;
        result->fact_context = source.fact_context;
        return result;
    }
    void inspection_copy_private(Environment &target, const Environment &source) {
        target.private_facts = source.private_facts;
        target.private_origins = source.private_origins;
        target.unknown_private = source.unknown_private;
    }
    void inspection_join(Environment &target, const Environment &left, const Environment &right,
                         const std::unordered_set<NodeId> &written) {
        std::vector<std::pair<NodeId, Entry>> merged;
        for (auto local : written) {
            if (!target.locals.contains(local)) continue;
            const auto a = left.locals.lookup(local), b = right.locals.lookup(local);
            Entry entry;
            if (a && b) {
                Value joined{};
                for (unsigned lane = 0; lane < inspect_node(local).type.lanes && lane < 4; ++lane)
                    joined[lane] = join_lane(facts(*a)[lane], facts(*b)[lane]);
                entry.facts = store_facts(std::move(joined));
                entry.exposure = join_exposures(a->exposure, b->exposure);
            } else {
                entry.exposure = exposure(local, {~0u, ~0u, ~0u, ~0u}, true);
            }
            merged.emplace_back(local, std::move(entry));
        }
        // Build both kinds of joins before modifying either source. The target
        // can also be the existing accumulated state on a later exit edge.
        std::map<std::pair<std::uint32_t, std::uint32_t>, Value> private_facts;
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> private_origins;
        auto unknown = left.unknown_private;
        unknown.insert(right.unknown_private.begin(), right.unknown_private.end());
        for (const auto &[slot, stored] : left.private_facts) {
            const auto other = right.private_facts.find(slot);
            if (other == right.private_facts.end()) {
                unknown.insert(slot.first);
                continue;
            }
            auto &joined = private_facts[slot];
            for (unsigned lane = 0; lane < 4; ++lane) joined[lane] = join_lane(stored[lane], other->second[lane]);
            const auto a = left.private_origins.find(slot), b = right.private_origins.find(slot);
            if (a != left.private_origins.end() && b != right.private_origins.end())
                private_origins[slot] = join_exposures(a->second, b->second);
        }
        for (const auto &[slot, stored] : right.private_facts)
            if (!left.private_facts.contains(slot)) unknown.insert(slot.first);
        for (auto &[local, entry] : merged) target.locals[local] = std::move(entry);
        target.private_facts = std::move(private_facts);
        target.private_origins = std::move(private_origins);
        target.unknown_private = std::move(unknown);
        target.invalidate();
    }
    void inspection_take(Environment &target, const Environment &source, const std::unordered_set<NodeId> &written) {
        std::vector<std::pair<NodeId, Entry>> entries;
        for (auto local : written) {
            if (!target.locals.contains(local)) continue;
            Entry result;
            if (const auto entry = source.locals.lookup(local))
                result = *entry;
            else
                result.exposure = exposure(local, {~0u, ~0u, ~0u, ~0u}, true);
            // A definition may name a declaration private to the departed arm.
            // The copied facts/origin are self-contained; reevaluation is not.
            result.definition = invalid_node;
            entries.emplace_back(local, std::move(result));
        }
        for (auto &[local, entry] : entries) target.locals[local] = std::move(entry);
        inspection_copy_private(target, source);
        target.invalidate();
    }
    struct InspectionExits {
        const Environment &scope;
        const std::unordered_set<NodeId> &written;
        std::unique_ptr<Environment> breaks, continues;
    };
    void inspection_accumulate(std::unique_ptr<Environment> &target, const Environment &source,
                               const Environment &scope, const std::unordered_set<NodeId> &written) {
        if (!target) {
            target = inspection_snapshot(scope);
            inspection_take(*target, source, written);
        } else {
            inspection_join(*target, *target, source, written);
        }
    }
    void inspection_forget_private(Environment &env) {
        env.private_facts.clear();
        env.private_origins.clear();
        for (std::uint32_t allocation = 0; allocation < f.private_allocations.size(); ++allocation)
            env.unknown_private.insert(allocation);
        env.invalidate();
    }
    // A predicate may have been snapshotted before a mutable local changed.
    // Follow recorded provenance, and refine a local only while its current
    // definition is exactly the one consumed by that comparison.
    void inspection_integer_edge(std::uint32_t predicate_origin, bool truth, Environment &env,
                                 std::unordered_set<NodeId> &refined, unsigned depth = 0) {
        if (predicate_origin == ~0u || depth > 64) return;
        const auto source = exposures[predicate_origin];
        if (source.global || source.node == invalid_node) return;
        const auto &n = inspect_node(source.node);
        if (n.kind == NodeKind::local) {
            inspection_integer_edge(source.inputs[0], truth, env, refined, depth + 1);
            return;
        }
        if (n.kind == NodeKind::unary && n.unary == UnaryOp::logical_not) {
            inspection_integer_edge(source.inputs[0], !truth, env, refined, depth + 1);
            return;
        }
        if (n.kind == NodeKind::binary &&
            ((n.binary == BinaryOp::logical_and && truth) || (n.binary == BinaryOp::logical_or && !truth))) {
            inspection_integer_edge(source.inputs[0], truth, env, refined, depth + 1);
            inspection_integer_edge(source.inputs[1], truth, env, refined, depth + 1);
            return;
        }
        if (n.kind != NodeKind::binary || n.binary < BinaryOp::equal || n.binary > BinaryOp::greater_equal) return;
        const auto type = inspect_node(n.operands[0]).type;
        if (!type.is_scalar() || (!type.is_integer() && !type.is_bool())) return;
        // A literal bound is independent of intervening stores. Non-literal
        // bounds require the same reaching origin as at predicate evaluation.
        if (inspect_node(n.operands[1]).kind != NodeKind::constant && origin(n.operands[1], env) != source.inputs[1])
            return;
        const auto bound = value(n.operands[1], env)[0].word;
        if (!bound) return;
        auto current = source.inputs[0];
        for (unsigned alias_depth = 0; current != ~0u && alias_depth < 64; ++alias_depth) {
            const auto snapshot = exposures[current];
            if (snapshot.node == invalid_node || inspect_node(snapshot.node).kind != NodeKind::local) break;
            if (const auto entry = env.locals.lookup(snapshot.node); entry && entry->exposure == current) {
                auto copied = *entry;
                auto updated = facts(copied);
                const auto original = updated[0];
                auto domain = original.word       ? std::vector<std::uint32_t>{*original.word}
                              : original.integers ? *original.integers
                                                  : std::vector<std::uint32_t>{};
                if (!domain.empty()) {
                    std::erase_if(domain,
                                  [&](auto word) { return compare(word, *bound, type.scalar, n.binary) != truth; });
                    // Empty denotes an unreachable edge; retaining the wider
                    // facts is conservative until bottom states are explicit.
                    if (!domain.empty()) {
                        Lane narrowed;
                        if (domain.size() == 1)
                            narrowed = literal(domain.front(), type.scalar);
                        else
                            narrowed.integers = store_domain(std::move(domain));
                        narrowed.column = original.column;
                        if (!same_lane(original, narrowed)) {
                            updated[0] = std::move(narrowed);
                            copied.facts = store_facts(std::move(updated));
                            copied.refined = true;
                            env.locals[snapshot.node] = std::move(copied);
                            refined.insert(snapshot.node);
                            env.invalidate();
                        }
                    }
                }
            }
            if (snapshot.global) break;
            current = snapshot.inputs[0];
        }
    }
    void inspection_constrain(NodeId predicate, bool truth, Environment &env, std::unordered_set<NodeId> &refined) {
        const auto recorded_origin = origin(predicate, env);
        constrain(predicate, truth, env);
        inspection_integer_edge(recorded_origin, truth, env, refined);
    }

    bool inspect_block(BlockId id, Environment &env, InspectionExits *exits) {
        for (const auto &s : f.block(id).statements) {
            if (inspection_exhausted) return false;
            if (!inspection_remaining) {
                inspection_exhausted = true;
                return false;
            }
            --inspection_remaining;
            for (unsigned i = 0; i < s.operands.size(); ++i)
                if (i != 0 || (s.kind != StatementKind::declare_local && s.kind != StatementKind::assign_local &&
                               s.kind != StatementKind::for_))
                    (void)value(s.operands[i], env);
            if (s.kind == StatementKind::declare_local || s.kind == StatementKind::assign_local) {
                Entry result;
                if (s.operands[1] != invalid_node) {
                    result.facts = store_facts(value(s.operands[1], env));
                    result.fact_context = fact_context(env);
                    if (safe(s.operands[1])) result.definition = s.operands[1];
                }
                result.exposure = exposure(s.operands[0], {origin(s.operands[1], env), ~0u, ~0u, ~0u});
                if (s.kind == StatementKind::assign_local) env.invalidate_local_store();
                env.locals[s.operands[0]] = std::move(result);
            } else if (s.kind == StatementKind::private_write) {
                const auto index = value(s.operands[0], env)[0].word;
                if (index && *index < f.private_allocations[s.index].count) {
                    env.private_facts[{s.index, *index}] = value(s.operands[1], env);
                    env.private_origins[{s.index, *index}] = origin(s.operands[1], env);
                } else {
                    std::erase_if(env.private_facts, [&](const auto &entry) { return entry.first.first == s.index; });
                    std::erase_if(env.private_origins, [&](const auto &entry) { return entry.first.first == s.index; });
                    env.unknown_private.insert(s.index);
                }
                env.invalidate();
            } else if (s.kind == StatementKind::if_) {
                const auto condition = value(s.operands[0], env)[0].word;
                if (condition) {
                    const auto selected = *condition ? s.body : s.else_body;
                    if (selected != invalid_block && !inspect_block(selected, env, exits)) return false;
                } else {
                    std::unordered_set<NodeId> written;
                    collect_writes(s.body, written);
                    if (s.else_body != invalid_block) collect_writes(s.else_body, written);
                    auto yes = inspection_snapshot(env), no = inspection_snapshot(env);
                    inspection_constrain(s.operands[0], true, *yes, written);
                    inspection_constrain(s.operands[0], false, *no, written);
                    const bool yes_live = inspect_block(s.body, *yes, exits);
                    const bool no_live = s.else_body == invalid_block || inspect_block(s.else_body, *no, exits);
                    if (inspection_exhausted) return false;
                    if (!yes_live && !no_live) return false;
                    if (yes_live && no_live)
                        inspection_join(env, *yes, *no, written);
                    else
                        inspection_take(env, yes_live ? *yes : *no, written);
                }
            } else if (s.kind == StatementKind::for_ || s.kind == StatementKind::while_ ||
                       s.kind == StatementKind::loop) {
                if (!inspect_loop(s, env)) return false;
            } else if (s.kind == StatementKind::tile_dot) {
                // Keep the existing tile fallback treatment. Native tile writes
                // are opaque to this analysis and do not establish scalar facts.
                std::unordered_set<NodeId> written;
                collect_writes(s.body, written);
                loop_fixed_point(s, env, written);
                auto body = inspection_snapshot(env);
                bool ignored_exit = false;
                abstract_block(s.body, *body, ignored_exit);
                for (auto local : written) env.locals.erase(local);
                inspection_forget_private(env);
            } else if (s.kind == StatementKind::continue_ || s.kind == StatementKind::break_) {
                if (exits) {
                    auto &target = s.kind == StatementKind::continue_ ? exits->continues : exits->breaks;
                    inspection_accumulate(target, env, exits->scope, exits->written);
                }
                return false;
            } else if (s.kind == StatementKind::return_) {
                return false;
            }
        }
        return true;
    }
    // Summarize a canonical unsigned counter before replaying the loop lattice.
    // This supplies possible header values, including the final failed test;
    // it neither removes a trip nor substitutes a literal into shader code.
    void seed_bounded_loop_header(const Statement &loop, const Environment &env,
                                  std::unordered_map<NodeId, Value> &header) {
        if (loop.kind != StatementKind::loop) return;
        const auto &body = f.block(loop.body).statements;
        if (body.empty() || body.back().kind != StatementKind::assign_local) return;
        const auto counter = body.back().operands[0];
        if (inspect_node(counter).type != type_of<std::uint32_t>() || !header.contains(counter)) return;
        std::unordered_map<NodeId, NodeId> definitions;
        for (const auto &s : body)
            if (s.kind == StatementKind::declare_local && s.operands[1] != invalid_node &&
                !mutable_locals[s.operands[0]])
                definitions.emplace(s.operands[0], s.operands[1]);
        const auto resolve = [&](NodeId id) {
            for (unsigned depth = 0; depth < 64; ++depth) {
                const auto found = definitions.find(id);
                if (found == definitions.end()) return id;
                id = found->second;
            }
            return invalid_node;
        };
        const auto increment = resolve(body.back().operands[1]);
        if (increment == invalid_node) return;
        const auto &add = inspect_node(increment);
        if (add.kind != NodeKind::binary || add.binary != BinaryOp::add || add.type != type_of<std::uint32_t>()) return;
        auto left = resolve(add.operands[0]), right = resolve(add.operands[1]);
        if (right == counter) std::swap(left, right);
        if (left != counter || right == invalid_node || inspect_node(right).kind != NodeKind::constant) return;
        const auto step = inspect_node(right).immediate[0];
        if (!step) return;
        std::size_t stores = 0;
        std::function<void(BlockId)> count_stores = [&](BlockId block) {
            for (const auto &s : f.block(block).statements) {
                if ((s.kind == StatementKind::assign_local || s.kind == StatementKind::for_) &&
                    s.operands[0] == counter)
                    ++stores;
                if (s.body != invalid_block) count_stores(s.body);
                if (s.else_body != invalid_block) count_stores(s.else_body);
            }
        };
        count_stores(loop.body);
        if (stores != 1) return;
        const auto guard = std::find_if(body.begin(), body.end(),
                                        [](const Statement &s) { return s.kind != StatementKind::declare_local; });
        if (guard == body.end() || guard->kind != StatementKind::if_ || guard->else_body != invalid_block) return;
        const auto &exit = f.block(guard->body).statements;
        if (exit.size() != 1 || exit[0].kind != StatementKind::break_) return;
        auto predicate = resolve(guard->operands[0]);
        bool active_truth = false;
        for (unsigned depth = 0; predicate != invalid_node && depth < 64; ++depth) {
            const auto &n = inspect_node(predicate);
            if (n.kind != NodeKind::unary || n.unary != UnaryOp::logical_not) break;
            active_truth = !active_truth;
            predicate = resolve(n.operands[0]);
        }
        if (predicate == invalid_node) return;
        const auto &comparison = inspect_node(predicate);
        if (comparison.kind != NodeKind::binary || comparison.binary < BinaryOp::less ||
            comparison.binary > BinaryOp::greater_equal)
            return;
        auto op = comparison.binary;
        left = resolve(comparison.operands[0]);
        right = resolve(comparison.operands[1]);
        if (right == counter) {
            std::swap(left, right);
            if (op == BinaryOp::less)
                op = BinaryOp::greater;
            else if (op == BinaryOp::less_equal)
                op = BinaryOp::greater_equal;
            else if (op == BinaryOp::greater)
                op = BinaryOp::less;
            else
                op = BinaryOp::less_equal;
        }
        if (left != counter || right == invalid_node || inspect_node(right).type != type_of<std::uint32_t>()) return;
        if (!active_truth) {
            if (op == BinaryOp::less)
                op = BinaryOp::greater_equal;
            else if (op == BinaryOp::less_equal)
                op = BinaryOp::greater;
            else if (op == BinaryOp::greater)
                op = BinaryOp::less_equal;
            else
                op = BinaryOp::less;
        }
        if (op != BinaryOp::less && op != BinaryOp::less_equal) return;
        std::unordered_set<NodeId> written, seen;
        collect_writes(loop.body, written);
        const auto invariant_bound = [&](auto &&self, NodeId id, unsigned depth) -> bool {
            if (id == invalid_node) return true;
            if (depth > 64) return false;
            id = resolve(id);
            if (id == invalid_node || written.contains(id)) return false;
            if (!seen.insert(id).second) return true;
            const auto &n = inspect_node(id);
            if (n.kind == NodeKind::private_read || anchored(n.kind)) return false;
            if (n.kind == NodeKind::local) return true;
            for (auto operand : n.operands)
                if (!self(self, operand, depth + 1)) return false;
            return true;
        };
        if (!invariant_bound(invariant_bound, right, 0)) return;
        auto prefix = inspection_snapshot(env);
        for (auto s = body.begin(); s != guard; ++s) {
            if (s->operands[1] == invalid_node) continue;
            Entry entry;
            entry.facts = store_facts(value(s->operands[1], *prefix));
            entry.fact_context = fact_context(*prefix);
            if (safe(s->operands[1])) entry.definition = s->operands[1];
            prefix->locals[s->operands[0]] = entry;
        }
        const auto begin = value(counter, env)[0].word;
        const auto bound = value(right, *prefix)[0];
        const auto maximum = bound.word                                   ? bound.word
                             : bound.integers && !bound.integers->empty() ? std::optional{bound.integers->back()}
                                                                          : std::nullopt;
        if (!begin || !maximum) return;
        const std::uint64_t end = static_cast<std::uint64_t>(*maximum) + (op == BinaryOp::less_equal ? 1 : 0);
        if (end <= *begin) return;
        const auto trips = (end - *begin + step - 1) / step;
        const auto last = static_cast<std::uint64_t>(*begin) + trips * step;
        if (trips >= 64 || last > std::numeric_limits<std::uint32_t>::max()) return;
        std::vector<std::uint32_t> domain;
        for (std::uint64_t i = *begin; i <= last; i += step) domain.push_back(static_cast<std::uint32_t>(i));
        Lane known;
        known.integers = store_domain(std::move(domain));
        header.at(counter)[0] = known;
    }

    bool inspect_loop(const Statement &loop, Environment &env) {
        std::unordered_set<NodeId> written;
        collect_writes(loop.body, written);
        if (loop.kind == StatementKind::for_) written.insert(loop.operands[0]);
        auto entry = inspection_snapshot(env);
        std::optional<std::uint32_t> for_begin, for_end;
        if (loop.kind == StatementKind::for_) {
            for_begin = value(loop.operands[1], env)[0].word;
            for_end = value(loop.operands[2], env)[0].word;
            // Bounds and step have already been inspected by the caller.
            if (for_begin && for_end && *for_begin >= *for_end) return true;
        }
        const bool for_zero_possible = !for_begin || !for_end || *for_begin >= *for_end;
        std::unordered_map<NodeId, Value> initial, header;
        std::unordered_map<NodeId, std::uint32_t> initial_origins, header_origins;
        for (auto local : written) {
            if (!entry->locals.contains(local)) continue;
            auto known = value(local, *entry);
            for (auto &lane : known) lane.column = {};
            if (std::any_of(known.begin(), known.end(), [](const auto &lane) {
                    return lane.word.has_value() || lane.ordered || static_cast<bool>(lane.integers);
                })) {
                initial[local] = header[local] = known;
                initial_origins[local] = header_origins[local] = origin(local, *entry);
            }
        }
        seed_bounded_loop_header(loop, *entry, header);
        auto header_state = [&](bool final_origins) {
            auto body = inspection_snapshot(*entry);
            body->constraints.clear();
            body->rows.clear();
            body->invalidate();
            for (auto local : written) body->locals.erase(local);
            for (const auto &[local, known] : header)
                body->locals[local] =
                    Entry{.facts = store_facts(known),
                          .exposure = final_origins ? exposure(local, {~0u, ~0u, ~0u, ~0u}, true)
                                                    : exposure(local, {header_origins.at(local), ~0u, ~0u, ~0u})};
            inspection_forget_private(*body);
            seed_induction_domain(loop, *entry, *body);
            return body;
        };
        // A header is a set of possible body-entry values, not the state of
        // one simulated trip. Continue therefore feeds the same backedge as
        // ordinary completion; the for induction domain already includes its
        // implicit increment. While reevaluates its condition at that header.
        auto transfer = [&](Environment &body, InspectionExits &exits) {
            if (loop.kind == StatementKind::while_) {
                const auto condition = value(loop.operands[0], body)[0].word;
                if (condition && !*condition) return false;
                std::unordered_set<NodeId> refined;
                inspection_constrain(loop.operands[0], true, body, refined);
            }
            return inspect_block(loop.body, body, &exits);
        };
        bool stable = header.empty();
        std::unordered_set<NodeId> changing;
        for (unsigned iteration = 0; !stable && iteration < 32; ++iteration) {
            if (inspection_exhausted) return false;
            auto body = header_state(false);
            InspectionExits exits{*entry, written};
            const bool normal = transfer(*body, exits);
            if (inspection_exhausted) return false;
            std::unique_ptr<Environment> latch;
            if (normal) inspection_accumulate(latch, *body, *entry, written);
            if (exits.continues) inspection_accumulate(latch, *exits.continues, *entry, written);
            changing.clear();
            for (auto &[local, known] : header) {
                const auto found = latch ? latch->locals.lookup(local) : nullptr;
                Value next = initial.at(local);
                if (latch) {
                    next = {};
                    if (found)
                        for (unsigned lane = 0; lane < inspect_node(local).type.lanes && lane < 4; ++lane)
                            next[lane] = join_lane(initial.at(local)[lane], facts(*found)[lane]);
                }
                header_origins[local] =
                    found ? join_exposures(initial_origins.at(local), found->exposure) : initial_origins.at(local);
                for (unsigned lane = 0; lane < inspect_node(local).type.lanes && lane < 4; ++lane)
                    if (!same_lane(next[lane], known[lane])) changing.insert(local);
                known = std::move(next);
            }
            if (changing.empty()) {
                stable = true;
            } else if (iteration == 15) {
                for (auto local : changing) {
                    if (inspect_node(local).type.scalar == ScalarKind::f32) uncertain_float_expressions.insert(local);
                    header[local] = {};
                }
                fallback("loop-fixed-point-widened", false);
            }
        }
        if (!stable) {
            for (auto &[local, known] : header) {
                known = {};
                if (inspect_node(local).type.scalar == ScalarKind::f32) uncertain_float_expressions.insert(local);
            }
            fallback("loop-fixed-point-widened", false);
        }
        auto body = header_state(true);
        auto final_header = inspection_snapshot(*body);
        InspectionExits exits{*entry, written};
        bool natural_exit = false;
        if (loop.kind == StatementKind::while_) {
            const auto condition = value(loop.operands[0], *body)[0].word;
            natural_exit = !condition || !*condition;
        }
        const bool normal = transfer(*body, exits);
        if (inspection_exhausted) return false;
        if (loop.kind == StatementKind::for_)
            natural_exit = for_zero_possible || normal || static_cast<bool>(exits.continues);
        std::unique_ptr<Environment> after;
        if (natural_exit) inspection_accumulate(after, *final_header, *entry, written);
        if (exits.breaks) inspection_accumulate(after, *exits.breaks, *entry, written);
        if (!after) return false;
        inspection_take(env, *after, written);
        // Numeric convergence does not imply converged origins. Keep the
        // existing complete definition closure for later consumers of a loop
        // result, without treating every possible exit as an uncertain float.
        for (auto local : written)
            if (const auto known = env.locals.lookup(local)) {
                auto copied = *known;
                copied.exposure = exposure(local, {~0u, ~0u, ~0u, ~0u}, true);
                env.locals[local] = std::move(copied);
            }
        inspection_forget_private(env);
        return true;
    }

    void abstract_block(BlockId id, Environment &env, bool &exit_hazard) {
        for (const auto &s : f.block(id).statements) {
            if (inspect_literal_exposure) {
                if (!inspection_remaining) {
                    inspection_exhausted = true;
                    exit_hazard = true;
                    return;
                }
                --inspection_remaining;
            }
            if (inspect_literal_exposure)
                for (unsigned i = 0; i < s.operands.size(); ++i)
                    if (i != 0 || (s.kind != StatementKind::declare_local && s.kind != StatementKind::assign_local &&
                                   s.kind != StatementKind::for_))
                        (void)value(s.operands[i], env);
            if (s.kind == StatementKind::declare_local || s.kind == StatementKind::assign_local) {
                Entry result;
                if (s.operands[1] != invalid_node) {
                    result.facts = store_facts(value(s.operands[1], env));
                    result.fact_context = fact_context(env);
                    if (safe(s.operands[1])) result.definition = s.operands[1];
                }
                if (inspect_literal_exposure)
                    result.exposure = exposure(s.operands[0], {origin(s.operands[1], env), ~0u, ~0u, ~0u});
                if (s.kind == StatementKind::assign_local) env.invalidate_local_store();
                env.locals[s.operands[0]] = std::move(result);
            } else if (inspect_literal_exposure && s.kind == StatementKind::private_write) {
                const auto index = value(s.operands[0], env)[0].word;
                if (index && *index < f.private_allocations[s.index].count) {
                    env.private_facts[{s.index, *index}] = value(s.operands[1], env);
                    env.private_origins[{s.index, *index}] = origin(s.operands[1], env);
                } else {
                    std::erase_if(env.private_facts, [&](const auto &entry) { return entry.first.first == s.index; });
                    std::erase_if(env.private_origins, [&](const auto &entry) { return entry.first.first == s.index; });
                    env.unknown_private.insert(s.index);
                }
                env.invalidate();
            } else if (s.kind == StatementKind::if_) {
                const auto condition = value(s.operands[0], env)[0].word;
                if (condition) {
                    const auto selected = *condition ? s.body : s.else_body;
                    if (selected != invalid_block) abstract_block(selected, env, exit_hazard);
                } else {
                    std::unordered_set<NodeId> written;
                    collect_writes(s.body, written);
                    if (s.else_body != invalid_block) collect_writes(s.else_body, written);
                    auto yes = env, no = env;
                    // Inspect the same feasible table rows and ordered ranges
                    // as rewriting. Otherwise a poison row excluded by this
                    // branch could hide an underflowing constant exposure.
                    constrain(s.operands[0], true, yes);
                    constrain(s.operands[0], false, no);
                    abstract_block(s.body, yes, exit_hazard);
                    if (s.else_body != invalid_block) abstract_block(s.else_body, no, exit_hazard);
                    std::vector<std::pair<NodeId, Entry>> merged;
                    for (const auto local : written) {
                        if (!env.locals.contains(local)) continue;
                        const auto y = yes.locals.lookup(local), n = no.locals.lookup(local);
                        Entry entry;
                        if (y && n) {
                            Value joined{};
                            for (unsigned lane = 0; lane < inspect_node(local).type.lanes && lane < 4; ++lane)
                                joined[lane] = join_lane(facts(*y)[lane], facts(*n)[lane]);
                            entry.facts = store_facts(std::move(joined));
                        }
                        if (inspect_literal_exposure && y && n)
                            entry.exposure = join_exposures(y->exposure, n->exposure);
                        merged.emplace_back(local, std::move(entry));
                    }
                    for (auto &[local, entry] : merged) env.locals[local] = std::move(entry);
                    if (inspect_literal_exposure) {
                        env.private_facts.clear();
                        env.private_origins.clear();
                        for (const auto &[slot, stored] : yes.private_facts) {
                            if (const auto found = no.private_facts.find(slot); found != no.private_facts.end()) {
                                auto &joined = env.private_facts[slot];
                                for (unsigned lane = 0; lane < 4; ++lane)
                                    joined[lane] = join_lane(stored[lane], found->second[lane]);
                                const auto y = yes.private_origins.find(slot), n = no.private_origins.find(slot);
                                if (y != yes.private_origins.end() && n != no.private_origins.end())
                                    env.private_origins[slot] = join_exposures(y->second, n->second);
                            } else
                                env.unknown_private.insert(slot.first);
                        }
                        for (const auto &[slot, stored] : no.private_facts)
                            if (!yes.private_facts.contains(slot)) env.unknown_private.insert(slot.first);
                        env.unknown_private.insert(yes.unknown_private.begin(), yes.unknown_private.end());
                        env.unknown_private.insert(no.unknown_private.begin(), no.unknown_private.end());
                    }
                    env.invalidate();
                }
            } else if (s.kind == StatementKind::for_ || s.kind == StatementKind::while_ ||
                       s.kind == StatementKind::loop || s.kind == StatementKind::tile_dot) {
                // Nested recurrences are summarized conservatively here. Their
                // own fixed point is computed when the rewriting walk reaches
                // them, without recursively multiplying analysis iterations.
                std::unordered_set<NodeId> written;
                collect_writes(s.body, written);
                if (s.kind == StatementKind::for_) written.insert(s.operands[0]);
                if (inspect_literal_exposure) {
                    // Reuse the loop lattice before inspecting the body. A
                    // constant recurrence may underflow only on a later trip.
                    // Widening retains its runtime origin instead of exposing
                    // an initial literal to native loop constant evaluation.
                    loop_fixed_point(s, env, written);
                    auto body = env;
                    seed_induction_domain(s, env, body);
                    bool ignored_exit = false;
                    abstract_block(s.body, body, ignored_exit);
                }
                if (!inspect_literal_exposure || s.kind == StatementKind::tile_dot)
                    for (auto local : written) env.locals.erase(local);
                env.invalidate();
                if (inspect_literal_exposure) {
                    env.private_facts.clear();
                    env.private_origins.clear();
                    for (std::uint32_t allocation = 0; allocation < f.private_allocations.size(); ++allocation)
                        env.unknown_private.insert(allocation);
                }
            } else if (s.kind == StatementKind::break_ || s.kind == StatementKind::continue_ ||
                       s.kind == StatementKind::return_) {
                // An unmodeled exit can expose an intermediate store rather
                // than the ordinary latch state. Widen affected outer locals.
                exit_hazard = true;
                return;
            }
        }
    }
    void loop_fixed_point(const Statement &loop, Environment &env, const std::unordered_set<NodeId> &written) {
        if (runtime_only_) {
            // Written locals cannot retain pre-loop runtime snapshot aliases.
            // The caller still resets memory/CSE epochs and private forwarding.
            for (auto local : written) env.locals.erase(local);
            env.invalidate();
            return;
        }
        std::unordered_map<NodeId, Value> entry, header;
        std::unordered_map<NodeId, std::uint32_t> entry_origins, header_origins;
        for (auto local : written)
            if (env.locals.contains(local)) {
                auto known = value(local, env);
                for (auto &lane : known) lane.column = {};
                if (std::any_of(known.begin(), known.end(), [](const auto &lane) {
                        return lane.word.has_value() || lane.ordered || static_cast<bool>(lane.integers);
                    })) {
                    entry[local] = known;
                    header[local] = known;
                    if (inspect_literal_exposure) entry_origins[local] = header_origins[local] = origin(local, env);
                }
            }
        if (header.empty()) {
            for (auto local : written) env.locals.erase(local);
            env.invalidate();
            return;
        }
        bool stable = false;
        // Join the zero-trip entry and the backedge. A bounded worklist avoids
        // unbounded compile time for induction recurrences; changing facts
        // widen to unknown, while already stable invariants are retained.
        std::unordered_set<NodeId> changing;
        for (unsigned iteration = 0; iteration < 32; ++iteration) {
            Environment body;
            // Abstract transfer consults only local/table facts. CSE and
            // private forwarding maps belong to the rewriting traversal.
            body.locals = env.locals;
            if (inspect_literal_exposure)
                for (std::uint32_t allocation = 0; allocation < f.private_allocations.size(); ++allocation)
                    body.unknown_private.insert(allocation);
            for (auto local : written) body.locals.erase(local);
            for (const auto &[local, known] : header)
                body.locals[local] = Entry{.facts = store_facts(known),
                                           .exposure = inspect_literal_exposure ? header_origins.at(local) : ~0u};
            bool exit_hazard = false;
            abstract_block(loop.body, body, exit_hazard);
            if (inspect_literal_exposure && exit_hazard)
                for (auto local : written)
                    if (inspect_node(local).type.scalar == ScalarKind::f32) uncertain_float_expressions.insert(local);
            changing.clear();
            for (auto &[local, known] : header) {
                const auto found = body.locals.lookup(local);
                Value next{};
                if (!exit_hazard && found)
                    for (unsigned lane = 0; lane < inspect_node(local).type.lanes && lane < 4; ++lane)
                        next[lane] = join_lane(entry.at(local)[lane], facts(*found)[lane]);
                if (inspect_literal_exposure)
                    header_origins[local] = !exit_hazard && found
                                                ? join_exposures(entry_origins.at(local), found->exposure)
                                                : exposure(local, {~0u, ~0u, ~0u, ~0u}, true);
                for (unsigned lane = 0; lane < inspect_node(local).type.lanes && lane < 4; ++lane)
                    if (!same_lane(next[lane], known[lane])) changing.insert(local);
                known = std::move(next);
            }
            if (changing.empty()) {
                stable = true;
                break;
            }
            if (iteration == 15) {
                if (inspect_literal_exposure)
                    for (auto local : changing)
                        if (inspect_node(local).type.scalar == ScalarKind::f32)
                            uncertain_float_expressions.insert(local);
                for (auto local : changing) header[local] = {};
                fallback("loop-fixed-point-widened", false);
            }
        }
        if (!stable) {
            // Propagate widening through dependent locals before accepting an
            // invariant. If that propagation also exhausts its worklist,
            // widening every written local is the safe final lattice state.
            for (auto &[local, known] : header) known = {};
            fallback("loop-fixed-point-widened", false);
        }
        env.invalidate();
        for (auto local : written) env.locals.erase(local);
        // Equal values do not imply converged provenance: later trips can
        // shift the same value through new stores. Consumers of the header
        // therefore retain the complete backedge definition closure.
        for (auto &[local, known] : header)
            env.locals[local] =
                Entry{.facts = store_facts(std::move(known)),
                      .exposure = inspect_literal_exposure ? exposure(local, {~0u, ~0u, ~0u, ~0u}, true) : ~0u};
    }
    void block(BlockId id, Environment &env) {
        auto statements = f.block(id).statements;
        // The back is the next statement. Appending a reversed selected arm
        // or unrolled body avoids shifting the entire remaining continuation.
        std::reverse(statements.begin(), statements.end());
        std::vector<Statement> output;
        while (!statements.empty()) {
            auto s = statements.back();
            statements.pop_back();
            std::vector<Statement> expanded;
            if (unroll(s, env, expanded)) {
                statements.insert(statements.end(), expanded.rbegin(), expanded.rend());
                continue;
            }
            const bool loop =
                s.kind == StatementKind::for_ || s.kind == StatementKind::while_ || s.kind == StatementKind::loop;
            std::unordered_set<NodeId> loop_writes;
            if (loop) {
                env.invalidate();
                collect_writes(s.body, loop_writes);
                if (s.kind == StatementKind::for_) loop_writes.insert(s.operands[0]);
                loop_fixed_point(s, env, loop_writes);
                env.expressions.clear();
                env.reads.clear();
                // Conditions involving a mutable index do not describe later iterations.
                env.constraints.clear();
                env.invalidate();
                // A loop can revisit a private slot. Keep the layout and use
                // generic loads unless each iteration establishes a value.
                env.private_values.clear();
                for (std::uint32_t allocation = 0; allocation < f.private_allocations.size(); ++allocation)
                    env.unknown_private.insert(allocation);
            }
            std::unordered_map<NodeId, NodeId> memo;
            if (s.kind == StatementKind::expression && s.operands[0] != invalid_node &&
                anchored(inspect_node(s.operands[0]).kind)) {
                const auto effect = s.operands[0];
                auto operands = inspect_node(effect).operands;
                for (auto &operand : operands) operand = rewrite(operand, env, memo);
                if (inspect_node(effect).operands != operands) {
                    f.node(effect).operands = operands;
                    changed_ = true;
                }
            }
            for (unsigned i = 0; i < s.operands.size(); ++i) {
                if (i == 0 && (s.kind == StatementKind::declare_local || s.kind == StatementKind::assign_local ||
                               s.kind == StatementKind::for_))
                    continue;
                if (i == 1 && (s.kind == StatementKind::declare_local || s.kind == StatementKind::assign_local) &&
                    retain_runtime[s.operands[0]]) {
                    std::unordered_map<NodeId, NodeId> runtime_memo;
                    const auto replacement = rewrite_runtime(s.operands[i], env, runtime_memo);
                    changed_ |= replacement != s.operands[i];
                    s.operands[i] = replacement;
                } else {
                    const auto replacement = rewrite(s.operands[i], env, memo);
                    changed_ |= replacement != s.operands[i];
                    s.operands[i] = replacement;
                }
            }
            std::vector<Statement> following;
            const bool specialized = specialize(id, s, env, following);
            if (!specialized && (s.kind == StatementKind::declare_local || s.kind == StatementKind::assign_local)) {
                const auto target = s.operands[0], source = s.operands[1];
                Entry entry;
                if (source != invalid_node) {
                    if (!runtime_only_) {
                        entry.facts = store_facts(value(source, env));
                        entry.fact_context = fact_context(env);
                    }
                    const auto &node = inspect_node(source);
                    if (node.kind == NodeKind::constant || invariant(node.kind) ||
                        (node.kind == NodeKind::local && !mutable_locals[source]))
                        entry.replacement = source;
                    if (node.kind == NodeKind::local && !mutable_locals[source]) entry.runtime_replacement = source;
                    if (safe(source)) {
                        entry.definition = source;
                    }
                    if (s.kind == StatementKind::declare_local && !mutable_locals[target] && safe(source) &&
                        node.kind != NodeKind::local && node.kind != NodeKind::constant) {
                        auto expression_key = key(node);
                        if (const auto found = env.expressions.lookup(expression_key)) {
                            entry.replacement = *found;
                            entry.runtime_replacement = *found;
                            s.operands[1] = *found;
                            ++stats.expressions_reused;
                            changed_ = true;
                        } else
                            env.expressions.emplace(std::move(expression_key), target);
                    }
                    if (s.kind == StatementKind::declare_local && !mutable_locals[target] &&
                        node.kind == NodeKind::buffer_read && tables.contains(node.index) && safe(node.operands[0])) {
                        const auto expression_key = key(node);
                        if (const auto found = env.expressions.lookup(expression_key)) {
                            entry.replacement = *found;
                            entry.runtime_replacement = *found;
                            s.operands[1] = *found;
                            ++stats.immutable_reads_reused;
                            changed_ = true;
                        } else
                            env.expressions.emplace(expression_key, target);
                    } else if (s.kind == StatementKind::declare_local && !mutable_locals[target] &&
                               node.kind == NodeKind::buffer_read && safe(node.operands[0]) &&
                               f.parameters[node.index].access == Access::read) {
                        const auto expression_key = key(node);
                        if (const auto found = env.reads.lookup(expression_key)) {
                            entry.replacement = *found;
                            entry.runtime_replacement = *found;
                            s.operands[1] = *found;
                            ++stats.expressions_reused;
                            changed_ = true;
                        } else
                            env.reads.emplace(expression_key, target);
                    }
                }
                if (s.kind == StatementKind::assign_local) env.invalidate_local_store();
                env.locals[target] = std::move(entry);
            }
            if (s.kind == StatementKind::private_write) {
                const auto &index = inspect_node(s.operands[0]);
                if (index.kind == NodeKind::constant && index.immediate[0] < f.private_allocations[s.index].count &&
                    (inspect_node(s.operands[1]).kind == NodeKind::constant ||
                     (inspect_node(s.operands[1]).kind == NodeKind::local && !mutable_locals[s.operands[1]]))) {
                    env.private_values[{s.index, index.immediate[0]}] = s.operands[1];
                } else {
                    std::erase_if(env.private_values, [&](const auto &entry) { return entry.first.first == s.index; });
                    env.unknown_private.insert(s.index);
                }
            }
            if (f.entry == EntryKind::compute && s.kind == StatementKind::if_ &&
                inspect_node(s.operands[0]).kind == NodeKind::constant) {
                const auto selected = inspect_node(s.operands[0]).immediate[0] ? s.body : s.else_body;
                if (selected != invalid_block) {
                    // Keep the selected statements in this environment and at
                    // this parent ID, including any newly generated guards.
                    const auto &selected_statements = f.block(selected).statements;
                    statements.insert(statements.end(), selected_statements.rbegin(), selected_statements.rend());
                }
                ++stats.branches_removed;
                changed_ = true;
                continue;
            }
            if (s.kind == StatementKind::if_) {
                std::unordered_set<NodeId> written;
                collect_writes(s.body, written);
                if (s.else_body != invalid_block) collect_writes(s.else_body, written);
                auto yes = env, no = env;
                constrain(s.operands[0], true, yes);
                constrain(s.operands[0], false, no);
                block(s.body, yes);
                if (s.else_body != invalid_block) block(s.else_body, no);
                env.invalidate();
                // Either arm may have written an alias. Reuse inside each arm
                // still sees dominating reads, but the merge starts a new
                // conservative memory epoch.
                env.reads.clear();
                std::vector<std::pair<NodeId, Entry>> merged;
                for (const auto local : written) {
                    if (!env.locals.contains(local)) continue;
                    const auto y = yes.locals.lookup(local), n = no.locals.lookup(local);
                    Entry entry;
                    if (y && n) {
                        if (!runtime_only_) {
                            Value joined{};
                            for (unsigned lane = 0; lane < inspect_node(local).type.lanes && lane < 4; ++lane)
                                joined[lane] = join_lane(facts(*y)[lane], facts(*n)[lane]);
                            entry.facts = store_facts(std::move(joined));
                        }
                        // The same snapshot may have different path-refined
                        // facts in the two arms. Merge its facts independently
                        // of the dominating aliases and pure definition.
                        if (y->replacement == n->replacement) entry.replacement = y->replacement;
                        if (y->runtime_replacement == n->runtime_replacement)
                            entry.runtime_replacement = y->runtime_replacement;
                        if (y->definition == n->definition) entry.definition = y->definition;
                    }
                    merged.emplace_back(local, std::move(entry));
                }
                for (auto &[local, entry] : merged) env.locals[local] = std::move(entry);
                env.private_values.clear();
                for (const auto &[slot, stored] : yes.private_values)
                    if (const auto found = no.private_values.find(slot);
                        found != no.private_values.end() && found->second == stored)
                        env.private_values[slot] = stored;
                env.unknown_private.insert(yes.unknown_private.begin(), yes.unknown_private.end());
                env.unknown_private.insert(no.unknown_private.begin(), no.unknown_private.end());
                // A conditional store removes the implicit initial-zero fact
                // even when one arm has no explicit map entry.
                for (const auto &[slot, stored] : yes.private_values)
                    if (!env.private_values.contains(slot)) env.unknown_private.insert(slot.first);
                for (const auto &[slot, stored] : no.private_values)
                    if (!env.private_values.contains(slot)) env.unknown_private.insert(slot.first);
            } else {
                if (s.body != invalid_block) {
                    auto child = env;
                    seed_induction_domain(s, env, child);
                    block(s.body, child);
                }
                if (s.else_body != invalid_block) {
                    auto child = env;
                    block(s.else_body, child);
                }
            }
            if (s.kind == StatementKind::tile_dot) {
                // Native tile lowering writes registers without executing its
                // scalar fallback. Neither the entry-zero fact nor facts from
                // a previous private write survive that operation.
                const auto output = f.tile_dots[s.index].private_output;
                std::erase_if(env.private_values, [&](const auto &entry) { return entry.first.first == output; });
                env.unknown_private.insert(output);
                std::unordered_set<NodeId> written;
                collect_writes(s.body, written);
                for (auto local : written) env.locals.erase(local);
                env.invalidate();
            }
            if (loop) {
                env.private_values.clear();
            }
            if (loop || s.kind == StatementKind::buffer_write || s.kind == StatementKind::texture_write ||
                s.kind == StatementKind::barrier || s.kind == StatementKind::tile_dot ||
                (s.kind == StatementKind::expression && s.operands[0] != invalid_node &&
                 anchored(inspect_node(s.operands[0]).kind)))
                env.reads.clear();
            output.push_back(s);
            output.insert(output.end(), following.begin(), following.end());
            if (f.entry == EntryKind::compute && (s.kind == StatementKind::return_ || s.kind == StatementKind::break_ ||
                                                  s.kind == StatementKind::continue_)) {
                changed_ |= !statements.empty();
                break;
            }
        }
        f.block(id).statements = std::move(output);
    }
    void sink_guard_dependencies() {
        // Recount the final graph, after every alias and CSE rewrite in this
        // traversal. Counts from the input graph are not valid for code motion.
        uses.assign(f.nodes.size(), 0);
        const auto reachable = structurally_reachable_blocks(f);
        for (const auto &block : f.blocks)
            if (reachable[block.id])
                for (const auto &s : block.statements) {
                    std::unordered_set<NodeId> seen;
                    std::function<void(NodeId)> count = [&](NodeId id) {
                        if (id == invalid_node || !seen.insert(id).second) return;
                        const auto &node = inspect_node(id);
                        if (node.kind == NodeKind::local) {
                            ++uses[id];
                            return;
                        }
                        for (auto operand : node.operands) count(operand);
                    };
                    for (unsigned i = 0; i < s.operands.size(); ++i) {
                        if (i == 0 && (s.kind == StatementKind::declare_local ||
                                       s.kind == StatementKind::assign_local || s.kind == StatementKind::for_))
                            continue;
                        count(s.operands[i]);
                    }
                }
        for (const auto &[parent, child] : guarded_regions) {
            auto &body = f.block(parent).statements;
            const auto guard = std::find_if(body.begin(), body.end(), [&](const auto &s) {
                return s.kind == StatementKind::if_ && s.body == child;
            });
            if (guard == body.end()) continue;
            std::unordered_map<NodeId, std::size_t> declarations;
            for (auto it = body.begin(); it != guard; ++it)
                if (it->kind == StatementKind::declare_local)
                    declarations[it->operands[0]] = static_cast<std::size_t>(it - body.begin());
            std::unordered_set<NodeId> seen;
            std::unordered_set<std::size_t> moved;
            std::function<void(NodeId)> visit = [&](NodeId id) {
                if (id == invalid_node || !seen.insert(id).second) return;
                const auto &n = inspect_node(id);
                if (n.kind == NodeKind::local) {
                    const auto found = declarations.find(id);
                    if (found == declarations.end() || uses[id] != 1 || mutable_locals[id]) return;
                    const auto initializer = body[found->second].operands[1];
                    if (!safe(initializer)) return;
                    moved.insert(found->second);
                    visit(initializer);
                    return;
                }
                for (auto operand : n.operands) visit(operand);
            };
            for (const auto &s : f.block(child).statements)
                if (s.kind == StatementKind::assign_local) visit(s.operands[1]);
            std::vector<Statement> retained, prefix;
            for (std::size_t i = 0; i < body.size(); ++i) (moved.contains(i) ? prefix : retained).push_back(body[i]);
            body = std::move(retained);
            auto &target = f.block(child).statements;
            target.insert(target.begin(), prefix.begin(), prefix.end());
        }
    }
    void scalarize_private() {
        // A private allocation has no observable address. Promote it only when
        // every access has a statically valid index; dynamic/invalid accesses
        // retain the original storage and its bounds diagnostics.
        const auto count = f.private_allocations.size();
        if (!count) return;
        std::vector<bool> eligible(count, true);
        std::vector<bool> has_reads(count);
        std::vector<std::unordered_set<std::uint32_t>> slots(count);
        for (std::size_t i = 0; i < count; ++i) eligible[i] = !f.private_allocations[i].element_type.is_matrix();
        auto access = [&](std::uint32_t allocation, NodeId index) {
            if (!eligible[allocation]) return;
            const auto &n = inspect_node(index);
            if (n.kind != NodeKind::constant || n.immediate[0] >= f.private_allocations[allocation].count)
                eligible[allocation] = false;
            else
                slots[allocation].insert(n.immediate[0]);
        };
        const auto reachable = structurally_reachable_blocks(f);
        std::vector<bool> live(f.nodes.size());
        std::function<void(NodeId)> visit = [&](NodeId id) {
            if (id == invalid_node || live[id]) return;
            live[id] = true;
            for (auto operand : inspect_node(id).operands) visit(operand);
        };
        for (const auto &b : f.blocks)
            if (reachable[b.id])
                for (const auto &s : b.statements)
                    for (auto operand : s.operands) visit(operand);
        for (const auto &n : f.nodes)
            if (live[n.id] && n.kind == NodeKind::private_read) {
                has_reads[n.index] = true;
                access(n.index, n.operands[0]);
            }
        for (const auto &b : f.blocks)
            if (reachable[b.id])
                for (const auto &s : b.statements) {
                    if (s.kind == StatementKind::private_write) access(s.index, s.operands[0]);
                    if (s.kind == StatementKind::tile_dot) eligible[f.tile_dots[s.index].private_output] = false;
                }
        std::map<std::pair<std::uint32_t, std::uint32_t>, NodeId> promoted;
        std::vector<Statement> prologue;
        for (std::uint32_t allocation = 0; allocation < count; ++allocation) {
            if (!eligible[allocation] || !has_reads[allocation]) continue;
            const auto needed = slots[allocation].size();
            if (!growth_allowed(needed * 2, needed)) {
                eligible[allocation] = false;
                continue;
            }
            const auto type = f.private_allocations[allocation].element_type;
            const auto zero = constant(type, {}, {});
            std::vector<std::uint32_t> ordered(slots[allocation].begin(), slots[allocation].end());
            std::sort(ordered.begin(), ordered.end());
            for (const auto slot : ordered) {
                const auto local = append(Node{.kind = NodeKind::local, .type = type});
                promoted[{allocation, slot}] = local;
                prologue.push_back(Statement{.kind = StatementKind::declare_local,
                                             .operands = {local, zero, invalid_node, invalid_node}});
            }
            added_nodes += needed * 2;
            added_statements += needed;
            stats.specialization_nodes_added += needed * 2;
            stats.specialization_statements_added += needed;
        }
        if (std::none_of(eligible.begin(), eligible.end(), [](bool value) { return value; })) return;
        std::unordered_map<NodeId, NodeId> aliases;
        for (const auto &n : f.nodes)
            if (n.kind == NodeKind::private_read && live[n.id] && eligible[n.index])
                aliases[n.id] = promoted.at({n.index, inspect_node(n.operands[0]).immediate[0]});
        for (auto &n : f.nodes)
            for (auto &operand : n.operands)
                if (const auto alias = aliases.find(operand); alias != aliases.end()) operand = alias->second;
        for (auto &b : f.blocks)
            if (reachable[b.id])
                for (auto &s : b.statements) {
                    if (s.kind == StatementKind::private_write && eligible[s.index]) {
                        if (has_reads[s.index]) {
                            s.operands[0] = promoted.at({s.index, inspect_node(s.operands[0]).immediate[0]});
                            s.kind = StatementKind::assign_local;
                        } else {
                            // Evaluation of a potentially failing value still occurs
                            // at this statement. DCE may remove only its pure form.
                            s.kind = StatementKind::expression;
                            s.operands = {s.operands[1], invalid_node, invalid_node, invalid_node};
                        }
                        s.index = 0;
                    }
                    for (auto &operand : s.operands)
                        if (const auto alias = aliases.find(operand); alias != aliases.end()) operand = alias->second;
                }
        auto &entry = f.block(f.entry_block).statements;
        entry.insert(entry.begin(), prologue.begin(), prologue.end());
        std::vector<std::uint32_t> remap(count);
        std::vector<SharedAllocation> allocations;
        for (std::uint32_t i = 0; i < count; ++i)
            if (!eligible[i]) {
                remap[i] = static_cast<std::uint32_t>(allocations.size());
                allocations.push_back(std::move(f.private_allocations[i]));
            }
        for (auto &n : f.nodes)
            if (n.kind == NodeKind::private_read) n.index = remap[n.index];
        for (auto &b : f.blocks)
            if (reachable[b.id])
                for (auto &s : b.statements)
                    if (s.kind == StatementKind::private_write) s.index = remap[s.index];
        for (auto &dot : f.tile_dots) dot.private_output = remap[dot.private_output];
        f.private_allocations = std::move(allocations);
        changed_ = true;
    }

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
        const auto reachable = structurally_reachable_blocks(f);
        // Private addresses do not escape this call-free IR. Inspect all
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
                for (const auto &s : b.statements)
                    for (unsigned i = 0; i < s.operands.size(); ++i)
                        if (i != 0 ||
                            (s.kind != StatementKind::declare_local && s.kind != StatementKind::assign_local)) {
                            demand(s.operands[i], 15u);
                            if (s.operands[i] != invalid_node) pending.push_back(s.operands[i]);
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
                f.parameters[table.parameter_index].access != Access::read ||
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
    bool run() {
        if (force_retain_runtime_) {
            // Same-prepare conservative policy, not an old NodeId bitmap.
            // Runtime CSE and read reuse still execute below.
            std::fill(retain_runtime.begin(), retain_runtime.end(), true);
            runtime_only_ = true;
            fallback("floating-exposure-prior-budget", false);
        } else if (!tables.empty() || has_uniform_private_reads) {
            // Complete this read-only transfer before rewriting any declaration.
            // Keeping only the final underflowing operation is insufficient:
            // an earlier literal would let the native compiler fold it anyway.
            Environment inspection;
            inspection_remaining = std::max<std::size_t>(4096, std::min<std::size_t>(131072, f.nodes.size() * 8));
            inspect_literal_exposure = true;
            (void)inspect_block(f.entry_block, inspection, nullptr);
            inspect_literal_exposure = false;
            if (inspection_exhausted) {
                std::fill(retain_runtime.begin(), retain_runtime.end(), true);
                runtime_only_ = true;
                fallback("floating-exposure-work-budget");
            } else if (!uncertain_float_expressions.empty() || !uncertain_origins.empty()) {
                // Snapshot dependencies capture the definitions that reached
                // each statement. On these exact paths, a later store cannot
                // become a dependency of an earlier read. Loop summaries and
                // unknown private indices retain the conservative global
                // definition walk below, which may include later stores.
                std::vector<std::uint32_t> pending_origins(uncertain_origins.begin(), uncertain_origins.end());
                std::vector<bool> visited(exposures.size());
                while (!pending_origins.empty()) {
                    const auto index = pending_origins.back();
                    pending_origins.pop_back();
                    if (index == ~0u || visited[index]) continue;
                    visited[index] = true;
                    const auto &source = exposures[index];
                    if (source.global)
                        uncertain_float_expressions.insert(source.node);
                    else if (source.node != invalid_node)
                        retain_runtime[source.node] = true;
                    for (auto input : source.inputs) pending_origins.push_back(input);
                }
                std::vector<std::vector<NodeId>> definitions(f.nodes.size());
                std::vector<std::vector<NodeId>> private_sources(f.private_allocations.size());
                const auto reachable = structurally_reachable_blocks(f);
                for (const auto &body : f.blocks) {
                    if (reachable[body.id]) {
                        for (const auto &s : body.statements) {
                            if (s.kind == StatementKind::declare_local || s.kind == StatementKind::assign_local) {
                                definitions[s.operands[0]].push_back(s.operands[1]);
                            } else if (s.kind == StatementKind::private_write) {
                                private_sources[s.index].push_back(s.operands[1]);
                            }
                        }
                    }
                }
                std::vector<NodeId> pending(uncertain_float_expressions.begin(), uncertain_float_expressions.end());
                std::vector<bool> seen_global(f.nodes.size());
                while (!pending.empty()) {
                    const auto id = pending.back();
                    pending.pop_back();
                    if (id == invalid_node || seen_global[id]) continue;
                    seen_global[id] = true;
                    retain_runtime[id] = true;
                    for (auto operand : inspect_node(id).operands) pending.push_back(operand);
                    for (auto source : definitions[id]) pending.push_back(source);
                    if (inspect_node(id).kind == NodeKind::private_read)
                        for (auto source : private_sources[inspect_node(id).index]) pending.push_back(source);
                }
            }
        }
        if (runtime_only_) fallback("floating-exposure-runtime-only-transfer", false);
        Environment env;
        block(f.entry_block, env);
        if (!guarded_regions.empty()) sink_guard_dependencies();
        scalarize_private();
        ++stats.dataflow_iterations;
        return changed_;
    }
};

} // namespace runes::ir::detail
