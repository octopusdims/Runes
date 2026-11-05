#include "normalized.hpp"
#include <runes/dsl/recorder.hpp>
#include "ast/aggregate.hpp"
#include "ast/function_publication.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <chrono>
#include <span>

namespace runes::ad::detail {
namespace {
using NodeId = ast::ExprId;
using BlockId = ast::BlockId;
using Scalar = runes::ScalarKind;
struct Failure {
    Error error;
};

class Lowering {
    const NormalizedFunction &source;
    const TransformRequest &request;
    std::shared_ptr<ast::Function> body{std::make_shared<ast::Function>()};
    TransformReport report;
    enum class Accumulation { empty, known, conditional };
    std::vector<NodeId> primal, derivative, written;
    std::vector<Accumulation> accumulated;
    std::vector<bool> active, needed;
    std::vector<std::size_t> expression_cost;
    std::vector<bool> recomputed;
    std::vector<const Instruction *> definitions;
    std::size_t statement_count{}, private_slots{};
    SourceLocation location;
    ast::ExprId source_node{ast::invalid_expr};

    [[noreturn]] void fail(std::string message, ErrorCode code = ErrorCode::unsupported) const {
        throw Failure{Error{.code = code,
                            .message = "Callable AD: " + std::move(message),
                            .location = location,
                            .node_id = source_node}};
    }
    void origin(OriginId id) {
        if (id == invalid_origin) {
            location = {};
            source_node = ast::invalid_expr;
            return;
        }
        const auto &o = source.origins[id];
        location = o.location;
        source_node = o.source_node;
    }
    void origin_value(ValueId id) { origin(source.values[id].origin); }
    static runes::Type type(Scalar scalar) { return {scalar, 1, 1}; }
    NodeId node(ast::Expression value) {
        if (body->nodes.size() >= request.options.max_generated_nodes || body->nodes.size() >= ast::invalid_expr)
            fail("generated node budget exceeded");
        value.id = static_cast<NodeId>(body->nodes.size());
        value.location = location;
        body->nodes.push_back(std::move(value));
        return body->nodes.back().id;
    }
    void statement(BlockId block, ast::Statement value) {
        if (statement_count >= request.options.max_generated_statements) fail("generated statement budget exceeded");
        value.location = location;
        body->blocks[block].statements.push_back(std::move(value));
        ++statement_count;
    }
    BlockId block() {
        if (body->blocks.size() >= ast::invalid_block || body->blocks.size() > request.options.max_generated_statements)
            fail("generated control block budget exceeded");
        const auto id = static_cast<BlockId>(body->blocks.size());
        body->blocks.push_back({id, {}});
        return id;
    }
    NodeId literal(Scalar scalar, std::uint32_t bits) {
        return node({.kind = ast::ExpressionKind::constant, .type = type(scalar), .immediate = {bits, 0, 0, 0}});
    }
    NodeId number(float value) { return literal(Scalar::f32, std::bit_cast<std::uint32_t>(value)); }
    NodeId local(Scalar scalar) {
        if (private_slots >= request.options.max_saved_bytes / 4) fail("private scalar storage budget exceeded");
        ++private_slots;
        const auto zero = literal(scalar, 0);
        const auto result = node({.kind = ast::ExpressionKind::local, .type = type(scalar)});
        statement(0, {.kind = ast::StatementKind::declare_local,
                      .operands = {result, zero, ast::invalid_expr, ast::invalid_expr}});
        return result;
    }
    void assign(BlockId block_id, NodeId output, NodeId value) {
        statement(block_id, {.kind = ast::StatementKind::assign_local,
                             .operands = {output, value, ast::invalid_expr, ast::invalid_expr}});
    }
    NodeId unary(runes::UnaryOp op, NodeId input) {
        return node({.kind = ast::ExpressionKind::unary,
                     .type = body->node(input).type,
                     .operands = {input, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                     .unary = op});
    }
    NodeId binary(runes::BinaryOp op, NodeId a, NodeId b) {
        return node({.kind = ast::ExpressionKind::binary,
                     .type = type(Scalar::f32),
                     .operands = {a, b, ast::invalid_expr, ast::invalid_expr},
                     .binary = op});
    }
    NodeId intrinsic(runes::IntrinsicOp op, NodeId a) {
        return node({.kind = ast::ExpressionKind::intrinsic,
                     .type = type(Scalar::f32),
                     .operands = {a, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                     .intrinsic = op});
    }
    NodeId neg(NodeId value) { return unary(runes::UnaryOp::negate, value); }
    NodeId add(NodeId a, NodeId b) { return binary(runes::BinaryOp::add, a, b); }
    NodeId mul(NodeId a, NodeId b) { return binary(runes::BinaryOp::multiply, a, b); }
    NodeId div(NodeId a, NodeId b) { return binary(runes::BinaryOp::divide, a, b); }
    NodeId compare(runes::BinaryOp op, NodeId a, NodeId b) {
        return node({.kind = ast::ExpressionKind::binary,
                     .type = type(Scalar::bool_),
                     .operands = {a, b, ast::invalid_expr, ast::invalid_expr},
                     .binary = op});
    }
    NodeId representation(NodeId value) {
        return node({.kind = ast::ExpressionKind::bitcast,
                     .type = type(Scalar::u32),
                     .operands = {value, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr}});
    }
    NodeId selected_second(const Evaluate &e) {
        // Semantic extrema copy one operand exactly. A different result
        // representation proves that the second operand won; ties (including
        // signed zeros) and unordered inputs retain the first. This consumes
        // the semantic primal, without recognizing its backend implementation.
        return compare(runes::BinaryOp::not_equal, representation(primal[e.result]),
                       representation(primal[e.operands[0]]));
    }
    NodeId positive(NodeId value) {
        const auto bits = representation(value);
        return compare(runes::BinaryOp::logical_and, compare(runes::BinaryOp::greater, bits, literal(Scalar::u32, 0)),
                       compare(runes::BinaryOp::less, bits, literal(Scalar::u32, 0x80000000u)));
    }
    NodeId negative(NodeId value) {
        return compare(runes::BinaryOp::greater, representation(value), literal(Scalar::u32, 0x80000000u));
    }
    NodeId choose(BlockId destination, NodeId predicate, NodeId a, NodeId b) {
        const auto result = local(Scalar::f32), yes = block(), no = block();
        statement(destination, {.kind = ast::StatementKind::if_,
                                .operands = {predicate, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                                .body = yes,
                                .else_body = no});
        assign(yes, result, a);
        assign(no, result, b);
        return result;
    }
    template <class Yes, class No>
    void reverse_branch(BlockId destination, NodeId predicate, Yes when_yes, No when_no) {
        const auto yes = block(), no = block();
        statement(destination, {.kind = ast::StatementKind::if_,
                                .operands = {predicate, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                                .body = yes,
                                .else_body = no});
        const auto incoming = accumulated;
        when_yes(yes);
        const auto yes_accumulated = accumulated;
        accumulated = incoming;
        when_no(no);
        for (std::size_t i = 0; i != accumulated.size(); ++i)
            if (accumulated[i] != yes_accumulated[i]) accumulated[i] = Accumulation::conditional;
    }

    std::span<const ValueId> differentiable_operands(const Evaluate &e) const {
        if (source.values[e.result].scalar != Scalar::f32) return {};
        switch (e.kind) {
        case ast::ExpressionKind::constant:
            return {};
        case ast::ExpressionKind::unary:
            return std::span{e.operands}.first(1);
        case ast::ExpressionKind::binary:
            return std::span{e.operands}.first(2);
        case ast::ExpressionKind::intrinsic:
            return std::span{e.operands}.first(runes::intrinsic_arity(e.intrinsic));
        default:
            return {};
        }
    }
    void activity(RegionId id) {
        for (const auto &instruction : source.regions[id].instructions) {
            if (const auto *e = std::get_if<Evaluate>(&instruction)) {
                definitions[e->result] = &instruction;
                for (const auto operand : differentiable_operands(*e))
                    active[e->result] = active[e->result] || active[operand];
            } else {
                const auto &c = std::get<Conditional>(instruction);
                activity(c.then_region);
                activity(c.else_region);
                for (const auto &merge : c.merges) {
                    definitions[merge.result] = &instruction;
                    active[merge.result] = source.values[merge.result].scalar == Scalar::f32 &&
                                           (active[merge.then_value] || active[merge.else_value]);
                }
            }
        }
    }
    void mark_needed() {
        std::vector<ValueId> pending(source.outputs.begin(), source.outputs.end());
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            if (!active[id] || needed[id]) continue;
            needed[id] = true;
            const auto *definition = definitions[id];
            if (!definition) continue;
            if (const auto *e = std::get_if<Evaluate>(definition)) {
                for (auto operand : differentiable_operands(*e)) pending.push_back(operand);
            } else {
                for (const auto &merge : std::get<Conditional>(*definition).merges)
                    if (merge.result == id) {
                        pending.push_back(merge.then_value);
                        pending.push_back(merge.else_value);
                        break;
                    }
            }
        }
    }
    bool live(ValueId value) const { return active[value] && needed[value]; }
    NodeId tangent(ValueId value) { return live(value) ? derivative[value] : number(0.f); }

    // Multiply a tangent/adjoint by one elementary partial. Identity rules
    // deliberately preserve the supplied value instead of multiplying by 1.
    NodeId weighted(BlockId destination, const Evaluate &e, std::size_t operand, NodeId weight) {
        const auto a = primal[e.operands[0]];
        if (e.kind == ast::ExpressionKind::unary && e.unary == runes::UnaryOp::negate) return neg(weight);
        if (e.kind == ast::ExpressionKind::binary) {
            const auto b = primal[e.operands[1]];
            switch (e.binary) {
            case runes::BinaryOp::add:
                return weight;
            case runes::BinaryOp::subtract:
                return operand == 0 ? weight : neg(weight);
            case runes::BinaryOp::multiply:
                return mul(weight, operand == 0 ? b : a);
            case runes::BinaryOp::divide:
                return operand == 0 ? div(weight, b) : neg(div(mul(weight, a), mul(b, b)));
            default:
                fail("unsupported active binary operation");
            }
        }
        if (e.kind == ast::ExpressionKind::intrinsic) {
            switch (e.intrinsic) {
            case runes::IntrinsicOp::sqrt:
                return div(mul(weight, number(.5f)), primal[e.result]);
            case runes::IntrinsicOp::sin:
                return mul(weight, intrinsic(runes::IntrinsicOp::cos, a));
            case runes::IntrinsicOp::cos:
                return neg(mul(weight, intrinsic(runes::IntrinsicOp::sin, a)));
            case runes::IntrinsicOp::exp:
                return mul(weight, primal[e.result]);
            case runes::IntrinsicOp::exp2:
                return mul(mul(weight, number(0.6931471805599453f)), primal[e.result]);
            case runes::IntrinsicOp::log2:
                return div(weight, mul(a, number(0.6931471805599453f)));
            case runes::IntrinsicOp::acos:
                return neg(div(weight, intrinsic(runes::IntrinsicOp::sqrt,
                                                 binary(runes::BinaryOp::subtract, number(1.f), mul(a, a)))));
            case runes::IntrinsicOp::atan2: {
                const auto b = primal[e.operands[1]];
                return div(mul(weight, operand == 0 ? b : neg(a)), add(mul(a, a), mul(b, b)));
            }
            case runes::IntrinsicOp::pow:
                return operand == 0 ? div(mul(mul(weight, primal[e.operands[1]]), primal[e.result]), a)
                                    : mul(mul(weight, primal[e.result]),
                                          mul(intrinsic(runes::IntrinsicOp::log2, a), number(0.6931471805599453f)));
            case runes::IntrinsicOp::ordered_min:
            case runes::IntrinsicOp::ordered_max: {
                const auto selected = selected_second(e);
                return choose(destination, selected, operand == 1 ? weight : number(0.f),
                              operand == 0 ? weight : number(0.f));
            }
            case runes::IntrinsicOp::abs: {
                const auto nonpositive = choose(destination, negative(a), neg(weight), number(0.f));
                return choose(destination, positive(a), weight, nonpositive);
            }
            case runes::IntrinsicOp::fma:
                return operand == 2 ? weight : mul(weight, primal[e.operands[1 - operand]]);
            default:
                fail("unsupported active intrinsic");
            }
        }
        fail("unsupported active scalar operation");
    }
    NodeId primal_expression(const Evaluate &e) {
        ast::Expression result{.kind = e.kind,
                               .type = type(source.values[e.result].scalar),
                               .immediate = e.immediate,
                               .unary = e.unary,
                               .binary = e.binary,
                               .intrinsic = e.intrinsic};
        for (std::size_t i = 0; i != 4; ++i)
            if (e.operands[i] != invalid_value) result.operands[i] = primal[e.operands[i]];
        return node(std::move(result));
    }
    void save_primal(ValueId id) {
        origin_value(id);
        primal[id] = local(source.values[id].scalar);
        if (source.values[id].scalar == Scalar::bool_)
            ++report.saved_predicates;
        else
            ++report.saved_primal_lanes;
    }
    // Keep control decisions and merge snapshots materialized. Other pure
    // expressions may be replayed from immutable inputs/snapshots, with a
    // tree-cost bound that also counts repeated operands (e.g. x*x).
    void prepare_primals(RegionId region) {
        constexpr std::size_t max_expression_cost = 8;
        for (const auto &instruction : source.regions[region].instructions) {
            if (const auto *e = std::get_if<Evaluate>(&instruction)) {
                std::size_t cost = 1;
                for (const auto operand : e->operands)
                    if (operand != invalid_value) cost += expression_cost[operand];
                if (request.options.primal_storage == PrimalStorage::recompute_bounded &&
                    source.values[e->result].scalar != Scalar::bool_ && cost <= max_expression_cost) {
                    origin_value(e->result);
                    primal[e->result] = primal_expression(*e);
                    expression_cost[e->result] = cost;
                    recomputed[e->result] = true;
                    ++report.recomputed_primal_lanes;
                } else
                    save_primal(e->result);
            } else {
                const auto &c = std::get<Conditional>(instruction);
                prepare_primals(c.then_region);
                prepare_primals(c.else_region);
                for (const auto &merge : c.merges) save_primal(merge.result);
            }
        }
    }
    void forward(RegionId region, BlockId destination) {
        for (const auto &instruction : source.regions[region].instructions) {
            if (const auto *e = std::get_if<Evaluate>(&instruction)) {
                origin_value(e->result);
                if (!recomputed[e->result]) assign(destination, primal[e->result], primal_expression(*e));
                if (request.mode == Mode::jvp && live(e->result)) {
                    NodeId value = ast::invalid_expr;
                    const auto operands = differentiable_operands(*e);
                    for (std::size_t i = 0; i != operands.size(); ++i)
                        if (live(operands[i])) {
                            const auto contribution = weighted(destination, *e, i, derivative[operands[i]]);
                            value = value == ast::invalid_expr ? contribution : add(value, contribution);
                        }
                    assign(destination, derivative[e->result], value == ast::invalid_expr ? number(0.f) : value);
                }
            } else {
                const auto &c = std::get<Conditional>(instruction);
                origin(c.origin);
                const auto yes = block(), no = block();
                statement(destination,
                          {.kind = ast::StatementKind::if_,
                           .operands = {primal[c.predicate], ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                           .body = yes,
                           .else_body = no});
                forward(c.then_region, yes);
                forward(c.else_region, no);
                for (const auto &merge : c.merges) {
                    origin_value(merge.result);
                    assign(yes, primal[merge.result], primal[merge.then_value]);
                    assign(no, primal[merge.result], primal[merge.else_value]);
                    if (request.mode == Mode::jvp && live(merge.result)) {
                        assign(yes, derivative[merge.result], tangent(merge.then_value));
                        assign(no, derivative[merge.result], tangent(merge.else_value));
                    }
                }
            }
        }
    }
    void accumulate(BlockId destination, ValueId target, NodeId contribution) {
        if (!live(target)) return;
        auto &state = accumulated[target];
        if (state == Accumulation::known) {
            assign(destination, derivative[target], add(derivative[target], contribution));
            return;
        }
        if (state == Accumulation::conditional) {
            const auto yes = block(), no = block();
            statement(destination,
                      {.kind = ast::StatementKind::if_,
                       .operands = {written[target], ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                       .body = yes,
                       .else_body = no});
            assign(yes, derivative[target], add(derivative[target], contribution));
            assign(no, derivative[target], contribution);
        } else
            assign(destination, derivative[target], contribution);
        assign(destination, written[target], literal(Scalar::bool_, 1));
        state = Accumulation::known;
    }
    template <class F> void with_adjoint(BlockId destination, ValueId result, F &&propagate) {
        // An unselected expression has no contribution, which is distinct from
        // an actual zero adjoint: propagating zero through sqrt(0) produces NaN.
        if (accumulated[result] == Accumulation::known)
            propagate(destination);
        else if (accumulated[result] == Accumulation::conditional)
            reverse_branch(destination, written[result], propagate, [](BlockId) {});
    }
    void reverse(RegionId region, BlockId destination) {
        const auto &instructions = source.regions[region].instructions;
        for (auto iterator = instructions.rbegin(); iterator != instructions.rend(); ++iterator) {
            if (const auto *e = std::get_if<Evaluate>(&*iterator)) {
                if (!live(e->result)) continue;
                origin_value(e->result);
                const auto propagate = [&](BlockId target) {
                    const auto weight = derivative[e->result];
                    if (e->kind == ast::ExpressionKind::intrinsic &&
                        (e->intrinsic == runes::IntrinsicOp::ordered_min ||
                         e->intrinsic == runes::IntrinsicOp::ordered_max)) {
                        const auto predicate = selected_second(*e);
                        reverse_branch(
                            target, predicate, [&](BlockId arm) { accumulate(arm, e->operands[1], weight); },
                            [&](BlockId arm) { accumulate(arm, e->operands[0], weight); });
                    } else if (e->kind == ast::ExpressionKind::intrinsic && e->intrinsic == runes::IntrinsicOp::abs) {
                        const auto a = primal[e->operands[0]];
                        reverse_branch(
                            target, positive(a), [&](BlockId arm) { accumulate(arm, e->operands[0], weight); },
                            [&](BlockId arm) {
                                reverse_branch(
                                    arm, negative(a),
                                    [&](BlockId negative) { accumulate(negative, e->operands[0], neg(weight)); },
                                    [](BlockId) {});
                            });
                    } else {
                        const auto operands = differentiable_operands(*e);
                        for (std::size_t i = 0; i != operands.size(); ++i)
                            if (live(operands[i])) accumulate(target, operands[i], weighted(target, *e, i, weight));
                    }
                };
                with_adjoint(destination, e->result, propagate);
            } else {
                const auto &c = std::get<Conditional>(*iterator);
                origin(c.origin);
                const auto yes = block(), no = block();
                statement(destination,
                          {.kind = ast::StatementKind::if_,
                           .operands = {primal[c.predicate], ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                           .body = yes,
                           .else_body = no});
                const auto incoming = accumulated;
                for (const auto &merge : c.merges)
                    if (live(merge.result)) {
                        origin_value(merge.result);
                        with_adjoint(yes, merge.result,
                                     [&](BlockId arm) { accumulate(arm, merge.then_value, derivative[merge.result]); });
                    }
                reverse(c.then_region, yes);
                const auto yes_accumulated = accumulated;
                accumulated = incoming;
                for (const auto &merge : c.merges)
                    if (live(merge.result)) {
                        origin_value(merge.result);
                        with_adjoint(no, merge.result,
                                     [&](BlockId arm) { accumulate(arm, merge.else_value, derivative[merge.result]); });
                    }
                reverse(c.else_region, no);
                for (std::size_t i = 0; i != accumulated.size(); ++i)
                    if (accumulated[i] != yes_accumulated[i]) accumulated[i] = Accumulation::conditional;
            }
        }
    }
    std::vector<NodeId> formal(runes::Type signature) {
        const auto id = node({.kind = ast::ExpressionKind::local, .type = signature});
        body->formals.push_back({ast::PassingMode::value, signature, id});
        if (signature.lanes == 1) return {id};
        std::vector<NodeId> values;
        for (std::uint32_t lane = 0; lane != signature.lanes; ++lane)
            values.push_back(node({.kind = ast::ExpressionKind::extract,
                                   .type = type(signature.scalar),
                                   .operands = {id, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                                   .index = lane}));
        return values;
    }
    NodeId pack(runes::Type signature, const std::vector<NodeId> &values) {
        if (signature.lanes == 1) return values[0];
        ast::Expression result{.kind = ast::ExpressionKind::construct,
                               .type = signature,
                               .immediate = {static_cast<std::uint32_t>(values.size()), 0, 0, 0}};
        std::copy(values.begin(), values.end(), result.operands.begin());
        return node(std::move(result));
    }
    void return_leaves(const std::vector<LeafRange> &leaves, const std::vector<ValueId> &ids, bool differentiated,
                       std::vector<NodeId> &values) {
        for (const auto &leaf : leaves) {
            std::vector<NodeId> lanes;
            for (std::uint32_t i = 0; i != leaf.lane_count; ++i) {
                const auto id = ids[leaf.first_lane + i];
                lanes.push_back(differentiated ? tangent(id) : primal[id]);
            }
            body->return_types.push_back(leaf.source_type);
            values.push_back(pack(leaf.source_type, lanes));
        }
    }

  public:
    Lowering(const NormalizedFunction &s, const TransformRequest &r)
        : source(s), request(r), primal(s.values.size(), ast::invalid_expr),
          derivative(s.values.size(), ast::invalid_expr), written(s.values.size(), ast::invalid_expr),
          accumulated(s.values.size(), Accumulation::empty), active(s.values.size()), needed(s.values.size()),
          expression_cost(s.values.size()), recomputed(s.values.size()), definitions(s.values.size()) {}
    TransformResult run() {
        body->callable = true;
        body->derivative_origin = request.mode == Mode::jvp   ? ast::DerivativeOrigin::jvp
                                  : request.mode == Mode::vjp ? ast::DerivativeOrigin::vjp
                                                              : ast::DerivativeOrigin::grad;
        report.mode = request.mode;
        report.primal_storage = request.options.primal_storage;
        body->name = request.mode == Mode::jvp ? "ad_jvp" : request.mode == Mode::vjp ? "ad_vjp" : "ad_grad";
        block();
        if (request.mode == Mode::grad &&
            (source.output_leaves.size() != 1 || source.output_leaves[0].source_type != runes::type_of<float>()))
            fail("grad requires one scalar float result");
        for (auto value : source.inputs) active[value] = source.values[value].scalar == Scalar::f32;
        activity(source.entry);
        mark_needed();
        for (const auto &leaf : source.input_leaves) {
            auto values = formal(leaf.source_type);
            for (std::uint32_t i = 0; i != leaf.lane_count; ++i) primal[source.inputs[leaf.first_lane + i]] = values[i];
        }
        if (request.mode == Mode::jvp)
            for (const auto &leaf : source.input_leaves) {
                auto values = formal(leaf.source_type);
                for (std::uint32_t i = 0; i != leaf.lane_count; ++i)
                    derivative[source.inputs[leaf.first_lane + i]] = values[i];
            }
        std::vector<NodeId> seeds;
        if (request.mode == Mode::vjp)
            for (const auto &leaf : source.output_leaves) {
                const auto values = formal(leaf.source_type);
                seeds.insert(seeds.end(), values.begin(), values.end());
            }
        prepare_primals(source.entry);
        for (ValueId id = 0; id < source.values.size(); ++id) {
            origin_value(id);
            if (live(id)) {
                ++report.active_float_lanes;
                if (derivative[id] == ast::invalid_expr) derivative[id] = local(Scalar::f32);
                if (request.mode != Mode::jvp) {
                    written[id] = local(Scalar::bool_);
                    ++report.saved_predicates;
                }
            }
        }
        forward(source.entry, 0);
        if (request.mode != Mode::jvp) {
            for (std::size_t i = 0; i != source.outputs.size(); ++i)
                accumulate(0, source.outputs[i], request.mode == Mode::grad ? number(1.f) : seeds[i]);
            reverse(source.entry, 0);
        }
        std::vector<NodeId> returns;
        if (request.mode != Mode::grad) return_leaves(source.output_leaves, source.outputs, false, returns);
        if (request.mode == Mode::jvp)
            return_leaves(source.output_leaves, source.outputs, true, returns);
        else
            return_leaves(source.input_leaves, source.inputs, true, returns);
        if (!request.result_type.is_void()) {
            const auto result = ast::detail::compose_aggregate(
                request.result_type, returns, [&](ast::Expression value) { return node(std::move(value)); });
            body->return_types = {request.result_type};
            returns = {result};
        }
        body->returns.push_back({std::move(returns), location});
        statement(0, {.kind = ast::StatementKind::return_values, .index = 0});
        report.source_functions = source.statistics.source_functions;
        report.source_nodes = source.statistics.source_nodes;
        report.expanded_calls = source.statistics.expanded_calls;
        report.unrolled_iterations = source.statistics.unrolled_iterations;
        report.normalized_values = source.values.size();
        report.generated_nodes = body->nodes.size();
        report.generated_statements = statement_count;
        report.saved_bytes = private_slots * 4;
        auto published = ast::detail::FunctionPublication::finish(*body);
        if (!published) throw Failure{published.error()};
        return {std::move(*published), report};
    }
};
} // namespace

std::expected<TransformResult, Error> differentiate_and_lower(const NormalizedFunction &source,
                                                              const TransformRequest &request) {
    try {
        if (auto valid = validate_normalized(source); !valid) return std::unexpected(valid.error());
        return Lowering{source, request}.run();
    } catch (const Failure &failure) {
        return std::unexpected(failure.error);
    }
}

std::expected<TransformResult, Error> transform(std::shared_ptr<const ast::Function> source,
                                                const TransformRequest &request) {
    if (dsl::detail::Recorder::try_current())
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "Callable AD transforms must run outside active DSL recording"});
    if (request.mode != Mode::jvp && request.mode != Mode::vjp && request.mode != Mode::grad)
        return std::unexpected(Error{.code = ErrorCode::unsupported, .message = "unknown Callable AD transform mode"});
    if (request.options.primal_storage != PrimalStorage::save_all &&
        request.options.primal_storage != PrimalStorage::recompute_bounded)
        return std::unexpected(
            Error{.code = ErrorCode::unsupported, .message = "unknown Callable AD primal storage policy"});
    const auto float_value = [](runes::Type type) {
        return type.scalar == runes::ScalarKind::f32 && type.columns == 1 && type.lanes >= 1 && type.lanes <= 4;
    };
    if (source && (source->return_types.size() != 1 || !float_value(source->return_types[0]) ||
                   std::any_of(source->formals.begin(), source->formals.end(), [&](const ast::FormalParameter &formal) {
                       return formal.mode != ast::PassingMode::value || !float_value(formal.type);
                   })))
        return std::unexpected(Error{
            .code = ErrorCode::unsupported,
            .message =
                "Callable AD root signature requires float scalar/vector value arguments and one float scalar/vector result"});
    const auto start = std::chrono::steady_clock::now();
    auto normalized = normalize_pure_callable(source, request.options);
    if (!normalized) return std::unexpected(normalized.error());
    auto product = differentiate_and_lower(*normalized, request);
    if (product)
        product->report.transform_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return product;
}
} // namespace runes::ad::detail
