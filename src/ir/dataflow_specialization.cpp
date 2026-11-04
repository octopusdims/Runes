#include "dataflow.hpp"

namespace runes::ir::detail {

auto StructuredDataflow::zero_exponent(NodeId source, const Environment &env) const -> bool {
    const auto n = inspect_node(source);
    const auto known = value(n.operands[0], env);
    for (unsigned lane = 0; lane < n.type.lanes; ++lane)
        if (!known[lane].finite || known[lane].lower != 0 || known[lane].upper != 0) return false;
    return true;
}

auto StructuredDataflow::specialize(BlockId parent, Statement &s, Environment &env, std::vector<Statement> &following)
    -> bool {
    if (s.kind != StatementKind::declare_local || s.operands[1] == invalid_node) return false;
    if (retain_runtime[s.operands[0]] || retain_runtime[s.operands[1]]) return false;
    const auto &node = inspect_node(s.operands[1]);
    if (node.kind != NodeKind::intrinsic || node.intrinsic != IntrinsicOp::exp || node.type.is_matrix()) return false;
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

auto StructuredDataflow::specialize_value_class(BlockId parent, Statement &s, Environment &env,
                                                std::vector<Statement> &following) -> bool {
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

auto StructuredDataflow::unroll(const Statement &loop, const Environment &env, std::vector<Statement> &expanded)
    -> bool {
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
    std::vector<NodeId> ordered_locals(locals.begin(), locals.end());
    std::sort(ordered_locals.begin(), ordered_locals.end());
    for (std::uint64_t iteration = 0; iteration < trips; ++iteration) {
        std::unordered_map<NodeId, NodeId> remap;
        remap[loop.operands[0]] = constant(
            type_of<std::uint32_t>(), {static_cast<std::uint32_t>(*begin + iteration * *step), 0, 0, 0}, loop.location);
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

auto StructuredDataflow::seed_induction_domain(const Statement &s, const Environment &env, Environment &child) -> void {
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
                    ((static_cast<std::uint64_t>(*maximum) - *begin.word + *step.word - 1) / *step.word) * *step.word <=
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

} // namespace runes::ir::detail
