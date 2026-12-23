#include "dataflow.hpp"

namespace runes::ir::detail {

auto StructuredDataflow::key(const Node &n) const -> SemanticKey {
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

auto StructuredDataflow::rewrite_runtime(NodeId id, const Environment &env, std::unordered_map<NodeId, NodeId> &memo,
                                         unsigned depth) -> NodeId {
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

auto StructuredDataflow::rewrite(NodeId id, Environment &env, std::unordered_map<NodeId, NodeId> &memo, unsigned depth)
    -> NodeId {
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

auto StructuredDataflow::block(BlockId id, Environment &env) -> void {
    // This pass rebuilds the block. Take ownership of its statement storage
    // before specialization potentially reallocates the block arena.
    auto statements = std::move(f.block(id).statements);
    // The back is the next statement. Appending a reversed selected arm
    // or unrolled body avoids shifting the entire remaining continuation.
    std::reverse(statements.begin(), statements.end());
    std::vector<Statement> output;
    output.reserve(statements.size());
    while (!statements.empty()) {
        auto s = std::move(statements.back());
        statements.pop_back();
        if (s.kind == StatementKind::call) {
            // A direct IR producer can use the same site at different points.
            // Leave its value expressions in place, including anchored effects.
            // Writebacks take effect together after evaluation of all inputs.
            const auto &site = f.module.calls[s.index];
            for (const auto id : writebacks(site)) env.locals.erase(id);
            env.invalidate();
            const auto &resources = f.module.functions[site.function].resources;
            if (std::any_of(resources.begin(), resources.end(),
                            [&](auto slot) { return f.parameters[slot].access != ResourceAccess::read; })) {
                // A writable slot may alias any of the caller's earlier reads.
                env.reads.clear();
                env.expressions.clear();
            }
            output.push_back(std::move(s));
            continue;
        }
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
                           f.parameters[node.index].access == ResourceAccess::read) {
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
        const auto kind = s.kind;
        output.push_back(std::move(s));
        output.insert(output.end(), following.begin(), following.end());
        if (f.entry == EntryKind::compute && (kind == StatementKind::return_ || kind == StatementKind::break_ ||
                                              kind == StatementKind::continue_)) {
            changed_ |= !statements.empty();
            break;
        }
    }
    f.block(id).statements = std::move(output);
}

auto StructuredDataflow::sink_guard_dependencies() -> void {
    // Recount the final graph, after every alias and CSE rewrite in this
    // traversal. Counts from the input graph are not valid for code motion.
    uses.assign(f.nodes.size(), 0);
    const auto reachable = runes::detail::structurally_reachable_blocks(f);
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
                    if (i == 0 && (s.kind == StatementKind::declare_local || s.kind == StatementKind::assign_local ||
                                   s.kind == StatementKind::for_))
                        continue;
                    count(s.operands[i]);
                }
            }
    for (const auto &[parent, child] : guarded_regions) {
        auto &body = f.block(parent).statements;
        const auto guard = std::find_if(body.begin(), body.end(),
                                        [&](const auto &s) { return s.kind == StatementKind::if_ && s.body == child; });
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

auto StructuredDataflow::scalarize_private() -> void {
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
    const auto reachable = runes::detail::structurally_reachable_blocks(f);
    std::vector<bool> live(f.nodes.size());
    std::function<void(NodeId)> visit = [&](NodeId id) {
        if (id == invalid_node || live[id]) return;
        live[id] = true;
        for (auto operand : inspect_node(id).operands) visit(operand);
    };
    for (const auto &b : f.blocks)
        if (reachable[b.id])
            for (const auto &s : b.statements) {
                if (s.kind == StatementKind::call)
                    for (const auto arg : f.module.calls[s.index].arguments) visit(arg);
                for (auto operand : s.operands) visit(operand);
            }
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
            prologue.push_back(
                Statement{.kind = StatementKind::declare_local, .operands = {local, zero, invalid_node, invalid_node}});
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
    // A private read can also be the root of a call argument. Replace it
    // with the promoted local at precisely the same evaluation point.
    for (auto &site : f.module.calls)
        for (auto &arg : site.arguments)
            if (const auto alias = aliases.find(arg); alias != aliases.end()) arg = alias->second;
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
                    changed_ = true;
                }
                for (auto &operand : s.operands)
                    if (const auto alias = aliases.find(operand); alias != aliases.end()) operand = alias->second;
            }
    if (!prologue.empty()) {
        auto &entry = f.block(f.entry_block).statements;
        entry.insert(entry.begin(), prologue.begin(), prologue.end());
        changed_ = true;
    }
    // Cleanup compacts allocations and dead nodes together. Until then,
    // unused private reads still need their original allocation IDs.
}

auto StructuredDataflow::run() -> bool {
    const bool has_calls = !f.module.functions.empty();
    if (has_calls) {
        // Literal-exposure analysis and loop cloning are intraprocedural.
        // Reuse dominating runtime expressions and reads independently in
        // each frame without exposing new literals to a different function.
        std::fill(retain_runtime.begin(), retain_runtime.end(), true);
        runtime_only_ = true;
        fallback("device-calls-runtime-only-transfer", false);
    } else if (force_retain_runtime_) {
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
            const auto reachable = runes::detail::structurally_reachable_blocks(f);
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
    if (runtime_only_ && !has_calls) fallback("floating-exposure-runtime-only-transfer", false);
    Environment env;
    block(f.entry_block, env);
    for (const auto &fn : f.module.functions) {
        Environment local;
        block(fn.entry_block, local);
    }
    if (!guarded_regions.empty()) sink_guard_dependencies();
    scalarize_private();
    ++stats.dataflow_iterations;
    return changed_;
}

} // namespace runes::ir::detail
