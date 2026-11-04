#include "dataflow.hpp"

namespace runes::ir::detail {

auto StructuredDataflow::origin(NodeId id, const Environment &env, unsigned depth) const -> std::uint32_t {
    if (id == invalid_node) return ~0u;
    const auto epoch = memo_epoch(env);
    if (const auto found = origin_memo.lookup(id, epoch)) return *found;
    const auto &n = inspect_node(id);
    if (n.kind == NodeKind::constant || invariant(n.kind)) return ~0u;
    if (n.kind == NodeKind::local) {
        if (const auto entry = env.locals.lookup(id); entry && entry->exposure != ~0u) return entry->exposure;
        return origin_memo.store(id, epoch, exposure(id, {~0u, ~0u, ~0u, ~0u}, true));
    }
    if (depth > 256 || anchored(n.kind)) return origin_memo.store(id, epoch, exposure(id, {~0u, ~0u, ~0u, ~0u}, true));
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

auto StructuredDataflow::inspection_snapshot(const Environment &source) -> std::unique_ptr<Environment> {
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

auto StructuredDataflow::inspection_copy_private(Environment &target, const Environment &source) -> void {
    target.private_facts = source.private_facts;
    target.private_origins = source.private_origins;
    target.unknown_private = source.unknown_private;
}

auto StructuredDataflow::inspection_join(Environment &target, const Environment &left, const Environment &right,
                                         const std::unordered_set<NodeId> &written) -> void {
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

auto StructuredDataflow::inspection_take(Environment &target, const Environment &source,
                                         const std::unordered_set<NodeId> &written) -> void {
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

auto StructuredDataflow::inspection_accumulate(std::unique_ptr<Environment> &target, const Environment &source,
                                               const Environment &scope, const std::unordered_set<NodeId> &written)
    -> void {
    if (!target) {
        target = inspection_snapshot(scope);
        inspection_take(*target, source, written);
    } else {
        inspection_join(*target, *target, source, written);
    }
}

auto StructuredDataflow::inspection_forget_private(Environment &env) -> void {
    env.private_facts.clear();
    env.private_origins.clear();
    for (std::uint32_t allocation = 0; allocation < f.private_allocations.size(); ++allocation)
        env.unknown_private.insert(allocation);
    env.invalidate();
}

auto StructuredDataflow::inspection_integer_edge(std::uint32_t predicate_origin, bool truth, Environment &env,
                                                 std::unordered_set<NodeId> &refined, unsigned depth) -> void {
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
            const auto values = integer_domain(original);
            std::vector<std::uint32_t> domain(values.begin(), values.end());
            if (!domain.empty()) {
                std::erase_if(domain, [&](auto word) { return compare(word, *bound, type.scalar, n.binary) != truth; });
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

auto StructuredDataflow::inspection_constrain(NodeId predicate, bool truth, Environment &env,
                                              std::unordered_set<NodeId> &refined) -> void {
    const auto recorded_origin = origin(predicate, env);
    constrain(predicate, truth, env);
    inspection_integer_edge(recorded_origin, truth, env, refined);
}

auto StructuredDataflow::inspect_block(BlockId id, Environment &env, InspectionExits *exits) -> bool {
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
        } else if (s.kind == StatementKind::for_ || s.kind == StatementKind::while_ || s.kind == StatementKind::loop) {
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

auto StructuredDataflow::seed_bounded_loop_header(const Statement &loop, const Environment &env,
                                                  std::unordered_map<NodeId, Value> &header) -> void {
    if (loop.kind != StatementKind::loop) return;
    const auto &body = f.block(loop.body).statements;
    if (body.empty() || body.back().kind != StatementKind::assign_local) return;
    const auto counter = body.back().operands[0];
    if (inspect_node(counter).type != type_of<std::uint32_t>() || !header.contains(counter)) return;
    std::unordered_map<NodeId, NodeId> definitions;
    for (const auto &s : body)
        if (s.kind == StatementKind::declare_local && s.operands[1] != invalid_node && !mutable_locals[s.operands[0]])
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
            if ((s.kind == StatementKind::assign_local || s.kind == StatementKind::for_) && s.operands[0] == counter)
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

auto StructuredDataflow::inspect_loop(const Statement &loop, Environment &env) -> bool {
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

auto StructuredDataflow::abstract_block(BlockId id, Environment &env, bool &exit_hazard) -> void {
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
                    if (inspect_literal_exposure && y && n) entry.exposure = join_exposures(y->exposure, n->exposure);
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
        } else if (s.kind == StatementKind::for_ || s.kind == StatementKind::while_ || s.kind == StatementKind::loop ||
                   s.kind == StatementKind::tile_dot) {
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

auto StructuredDataflow::loop_fixed_point(const Statement &loop, Environment &env,
                                          const std::unordered_set<NodeId> &written) -> void {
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
                header_origins[local] = !exit_hazard && found ? join_exposures(entry_origins.at(local), found->exposure)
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
                    if (inspect_node(local).type.scalar == ScalarKind::f32) uncertain_float_expressions.insert(local);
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

} // namespace runes::ir::detail
