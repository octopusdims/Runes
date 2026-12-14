#include "dataflow.hpp"

namespace runes::ir::detail {

auto StructuredDataflow::column_value(Column column, const Environment &env) const -> Lane {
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
        if (bounded_integer && std::find(integer_values.begin(), integer_values.end(), word) == integer_values.end()) {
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

auto StructuredDataflow::interval(double lower, double upper) -> Lane {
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

auto StructuredDataflow::binary_lane(BinaryOp op, const Lane &a, const Lane &b, ScalarKind input,
                                     ScalarKind output) const -> Lane {
    Lane result;
    if (input == ScalarKind::u32 || input == ScalarKind::i32 || input == ScalarKind::bool_) {
        if (a.word && b.word) {
            const auto value = runes::detail::integer_binary_word(op, input, *a.word, *b.word);
            return value ? literal(*value, output) : Lane{};
        }
        const auto lhs = integer_domain(a), rhs = integer_domain(b);
        if (lhs.empty() || rhs.empty() || lhs.size() * rhs.size() > 256) return result;
        std::vector<std::uint32_t> outputs;
        for (auto x : lhs)
            for (auto y : rhs) {
                const auto value = runes::detail::integer_binary_word(op, input, x, y);
                if (!value) return {};
                if (std::find(outputs.begin(), outputs.end(), *value) == outputs.end()) {
                    if (outputs.size() == 64) return {};
                    outputs.push_back(*value);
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
                const std::array values{static_cast<double>(a.lower) / b.lower, static_cast<double>(a.lower) / b.upper,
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

auto StructuredDataflow::refinement_sensitive(NodeId id, const Environment &env, unsigned depth) const -> bool {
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

auto StructuredDataflow::evaluate_value(NodeId id, const Environment &env, unsigned depth, Value &result) const
    -> void {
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
        for (unsigned lane = 0; lane < n.type.lanes; ++lane) result[lane] = literal(n.immediate[lane], n.type.scalar);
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
        for (unsigned lane = 0; lane < n.type.lanes; ++lane) result[lane] = value(n.operands[lane], env, depth + 1)[0];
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
                const bool touches_denormal =
                    out.ordered && ((out.lower < minimum && out.upper > 0) || (out.lower < 0 && out.upper > -minimum));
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
                result[lane] =
                    interval(minimum ? std::min(a[lane].lower, b[lane].lower) : std::max(a[lane].lower, b[lane].lower),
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

auto StructuredDataflow::evaluate_safe(NodeId id, unsigned depth) const -> bool {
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

auto StructuredDataflow::project(NodeId source, unsigned component, const Environment &env) -> std::optional<NodeId> {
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

auto StructuredDataflow::constrain(NodeId predicate, bool truth, Environment &env, unsigned depth) -> void {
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
    if (truth && b.word && inspect_node(n.operands[0]).type == type_of<float>()) {
        const auto bound = std::bit_cast<float>(*b.word);
        if (!std::isfinite(bound)) return;
        // A lazy vector component has no scalar local of its own. Refine
        // just that lane of the immutable snapshot in this branch.
        const auto &operand = inspect_node(n.operands[0]);
        auto local = operand.id;
        unsigned component = 0;
        if (operand.kind == NodeKind::extract) {
            local = operand.operands[0];
            if (local >= mutable_locals.size() || mutable_locals[local] || !inspect_node(local).type.is_vector())
                return;
            component = operand.index;
        }
        if (inspect_node(local).kind != NodeKind::local || n.binary == BinaryOp::not_equal) return;
        auto &entry = env.locals[local];
        auto updated = facts(entry);
        auto &lane = updated[component];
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
        entry.refined = true;
        entry.facts = store_facts(std::move(updated));
    }
}

auto StructuredDataflow::collect_writes(BlockId block, std::unordered_set<NodeId> &written) const -> void {
    for (const auto &s : f.block(block).statements) {
        if (s.kind == StatementKind::assign_local || s.kind == StatementKind::for_) written.insert(s.operands[0]);
        if (s.kind == StatementKind::call) {
            const auto outputs = writebacks(f.module.calls[s.index]);
            written.insert(outputs.begin(), outputs.end());
        }
        if (s.body != invalid_block) collect_writes(s.body, written);
        if (s.else_body != invalid_block) collect_writes(s.else_body, written);
    }
}

auto StructuredDataflow::columns(NodeId id, const Environment &env, std::vector<ObservedColumn> &out,
                                 std::unordered_set<NodeId> &seen, unsigned depth) const -> void {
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

auto StructuredDataflow::join_lane(const Lane &a, const Lane &b) const -> Lane {
    if (a.word && b.word && a.word == b.word) {
        auto result = a;
        result.column = {};
        return result;
    }
    Lane result;
    if (a.ordered && b.ordered) result = interval(std::min(a.lower, b.lower), std::max(a.upper, b.upper));
    const auto left = integer_domain(a), right = integer_domain(b);
    if (!left.empty() && !right.empty()) {
        std::vector<std::uint32_t> combined;
        combined.reserve(left.size() + right.size());
        combined.insert(combined.end(), left.begin(), left.end());
        combined.insert(combined.end(), right.begin(), right.end());
        std::sort(combined.begin(), combined.end());
        combined.erase(std::unique(combined.begin(), combined.end()), combined.end());
        if (combined.size() <= 64) result.integers = store_domain(std::move(combined));
    }
    return result;
}

auto StructuredDataflow::same_lane(const Lane &a, const Lane &b) -> bool {
    return a.word == b.word && a.finite == b.finite && a.ordered == b.ordered &&
           (!a.ordered || (a.lower == b.lower && a.upper == b.upper)) &&
           ((!a.integers && !b.integers) || (a.integers && b.integers && *a.integers == *b.integers));
}

} // namespace runes::ir::detail
