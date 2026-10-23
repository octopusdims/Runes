#include "normalized.hpp"
#include <runes/ir/aggregate.hpp>
#include "../ir/validation_detail.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace runes::ad::detail {
namespace {
struct Failure {
    Error error;
};
[[noreturn]] void fail(std::string message, SourceLocation location = {}, ir::NodeId node = ir::invalid_node,
                       ErrorCode code = ErrorCode::unsupported) {
    throw Failure{Error{.code = code,
                        .message = "Callable AD: " + std::move(message),
                        .location = std::move(location),
                        .node_id = node}};
}
constexpr std::size_t structural_depth_limit = 512;
using Lanes = std::vector<ValueId>;
using Environment = std::unordered_map<ir::NodeId, Lanes>;
using Anchor = std::pair<ir::BlockId, std::size_t>;

bool scalar_kind(ir::ScalarKind type) {
    return type == ir::ScalarKind::f32 || type == ir::ScalarKind::u32 || type == ir::ScalarKind::i32 ||
           type == ir::ScalarKind::bool_;
}
bool primitive(ir::Type type) {
    return scalar_kind(type.scalar) && type.columns == 1 && type.lanes >= 1 && type.lanes <= 4;
}
bool primitive_fields(ir::Type type) {
    if (!type.is_aggregate()) return primitive(type);
    for (std::size_t i = 0; i < type.aggregate->member_count(); ++i)
        if (!primitive_fields(ir::type_from_layout(type.aggregate->member_type(i)))) return false;
    return true;
}
bool valid_unary(ir::UnaryOp op) {
    switch (op) {
    case ir::UnaryOp::negate:
    case ir::UnaryOp::logical_not:
    case ir::UnaryOp::bit_not:
        return true;
    default:
        return false;
    }
}
bool valid_binary(ir::BinaryOp op) {
    switch (op) {
    case ir::BinaryOp::add:
    case ir::BinaryOp::subtract:
    case ir::BinaryOp::multiply:
    case ir::BinaryOp::divide:
    case ir::BinaryOp::modulo:
    case ir::BinaryOp::equal:
    case ir::BinaryOp::not_equal:
    case ir::BinaryOp::less:
    case ir::BinaryOp::less_equal:
    case ir::BinaryOp::greater:
    case ir::BinaryOp::greater_equal:
    case ir::BinaryOp::bit_and:
    case ir::BinaryOp::bit_or:
    case ir::BinaryOp::bit_xor:
    case ir::BinaryOp::logical_and:
    case ir::BinaryOp::logical_or:
    case ir::BinaryOp::shift_left:
    case ir::BinaryOp::shift_right:
        return true;
    default:
        return false;
    }
}
bool supported_intrinsic(ir::IntrinsicOp op) {
    switch (op) {
    case ir::IntrinsicOp::sqrt:
    case ir::IntrinsicOp::sin:
    case ir::IntrinsicOp::cos:
    case ir::IntrinsicOp::exp:
    case ir::IntrinsicOp::exp2:
    case ir::IntrinsicOp::log2:
    case ir::IntrinsicOp::acos:
    case ir::IntrinsicOp::atan2:
    case ir::IntrinsicOp::pow:
    case ir::IntrinsicOp::ordered_min:
    case ir::IntrinsicOp::ordered_max:
    case ir::IntrinsicOp::abs:
    case ir::IntrinsicOp::fma:
    case ir::IntrinsicOp::isfinite:
        return true;
    default:
        return false;
    }
}
bool expression_kind(ir::NodeKind kind) {
    return kind == ir::NodeKind::constant || kind == ir::NodeKind::unary || kind == ir::NodeKind::binary ||
           kind == ir::NodeKind::cast || kind == ir::NodeKind::intrinsic;
}
std::size_t arity(const Evaluate &e) {
    switch (e.kind) {
    case ir::NodeKind::constant:
        return 0;
    case ir::NodeKind::unary:
    case ir::NodeKind::cast:
        return 1;
    case ir::NodeKind::binary:
        return 2;
    case ir::NodeKind::intrinsic:
        return ir::intrinsic_arity(e.intrinsic);
    default:
        return 0;
    }
}
void add_checked(std::size_t &value, std::size_t increment, std::size_t limit, const char *name,
                 const SourceLocation &location = {}) {
    if (value > limit || increment > limit - value)
        fail(std::string{name} + " budget exceeded (limit " + std::to_string(limit) + ")", location);
    value += increment;
}
void add_call_context(Failure &failure, const ir::CallSite &call) {
    const auto name = call.callee && call.callee->body ? call.callee->body->name : "<invalid>";
    failure.error.message = "call to " + name + " at " + call.location.file + ":" + std::to_string(call.location.line) +
                            ": " + failure.error.message;
    if (failure.error.location.file.empty()) failure.error.location = call.location;
}

struct SourceInfo {
    const ir::RecordedFunction *source{};
    std::map<Anchor, const ir::CallSite *> calls;
    const ir::ReturnSite *terminal{};
    std::size_t height{};
};

class Normalizer {
    const TransformOptions &options;
    NormalizedFunction result;
    std::vector<SourceInfo> sources;
    std::unordered_map<const ir::RecordedFunction *, std::uint32_t> source_ids;
    std::unordered_set<const ir::RecordedFunction *> visiting;
    std::vector<std::optional<std::uint32_t>> constants;
    std::size_t source_statements{}, instruction_count{};

    // Bound recursive walks before invoking the existing recorded validator,
    // which also recursively visits expression and structured block graphs.
    void check_structure(const ir::Function &body) {
        struct Frame {
            std::uint32_t id;
            std::size_t child;
        };
        std::vector<std::uint8_t> marks(body.nodes.size());
        std::vector<std::size_t> heights(body.nodes.size());
        std::vector<Frame> stack;
        for (const auto &node : body.nodes) {
            if (node.id >= body.nodes.size())
                fail("invalid source node id", node.location, node.id, ErrorCode::invalid_program);
            if (marks[node.id] == 2) continue;
            stack.push_back({node.id, 0});
            marks[node.id] = 1;
            while (!stack.empty()) {
                auto &top = stack.back();
                const auto &current = body.nodes[top.id];
                if (top.child == current.operands.size()) {
                    std::size_t height = 1;
                    for (auto operand : current.operands)
                        if (operand != ir::invalid_node) height = std::max(height, 1 + heights[operand]);
                    if (height > structural_depth_limit)
                        fail("source expression depth exceeds 512", current.location, current.id);
                    heights[top.id] = height;
                    marks[top.id] = 2;
                    stack.pop_back();
                    continue;
                }
                const auto operand = current.operands[top.child++];
                if (operand == ir::invalid_node) continue;
                if (operand >= body.nodes.size())
                    fail("invalid source operand", current.location, current.id, ErrorCode::invalid_program);
                if (marks[operand] == 1)
                    fail("source expression cycle", current.location, current.id, ErrorCode::invalid_program);
                if (marks[operand] == 0) {
                    marks[operand] = 1;
                    stack.push_back({operand, 0});
                }
            }
        }
        marks.assign(body.blocks.size(), 0);
        heights.assign(body.blocks.size(), 0);
        for (const auto &block : body.blocks) {
            if (block.id >= body.blocks.size())
                fail("invalid source block id", {}, ir::invalid_node, ErrorCode::invalid_program);
            if (marks[block.id] == 2) continue;
            stack.push_back({block.id, 0});
            marks[block.id] = 1;
            while (!stack.empty()) {
                auto &top = stack.back();
                const auto &current = body.blocks[top.id];
                if (top.child == current.statements.size() * 2) {
                    std::size_t height = 1;
                    for (const auto &s : current.statements)
                        for (auto child : {s.body, s.else_body})
                            if (child != ir::invalid_block) height = std::max(height, 1 + heights[child]);
                    if (height > structural_depth_limit) fail("source control depth exceeds 512");
                    heights[top.id] = height;
                    marks[top.id] = 2;
                    stack.pop_back();
                    continue;
                }
                const auto &statement = current.statements[top.child / 2];
                const auto child = top.child++ % 2 ? statement.else_body : statement.body;
                if (child == ir::invalid_block) continue;
                if (child >= body.blocks.size())
                    fail("invalid source block reference", statement.location, ir::invalid_node,
                         ErrorCode::invalid_control_flow);
                if (marks[child] == 1)
                    fail("source block cycle", statement.location, ir::invalid_node, ErrorCode::invalid_control_flow);
                if (marks[child] == 0) {
                    marks[child] = 1;
                    stack.push_back({child, 0});
                }
            }
        }
    }

    std::uint32_t preflight(const ir::RecordedFunction &source, std::size_t depth) {
        if (depth > options.max_call_depth || depth > 64)
            fail("call depth budget exceeded (maximum " +
                 std::to_string(std::min(options.max_call_depth, std::size_t{64})) + ")");
        if (visiting.contains(&source)) fail("recursive Callable is unsupported");
        if (const auto found = source_ids.find(&source); found != source_ids.end()) {
            if (sources[found->second].height > std::min(options.max_call_depth, std::size_t{64}) - depth)
                fail("call depth budget exceeded through a reused Callable");
            return found->second;
        }
        if (!source.callable || !source.body || source.body->blocks.empty() ||
            source.body->entry_block >= source.body->blocks.size())
            fail("source is not a valid recorded Callable", {}, ir::invalid_node, ErrorCode::invalid_program);
        if (source.derivative_origin != ir::DerivativeOrigin::none)
            fail("higher-order differentiation of a generated Callable is unsupported");
        if (!source.captures.empty() || !source.body->parameters.empty())
            fail("resource parameters and captures are unsupported");
        if (!source.body->private_allocations.empty() || !source.body->shared_allocations.empty())
            fail("private/shared allocations are unsupported");
        add_checked(result.statistics.source_nodes, source.body->nodes.size(), options.max_source_nodes, "source node");
        if (sources.size() >= invalid_value || sources.size() >= options.max_generated_statements)
            fail("source function budget exceeded");
        const auto id = static_cast<std::uint32_t>(sources.size());
        sources.push_back(SourceInfo{.source = &source});
        source_ids.emplace(&source, id);
        visiting.insert(&source);
        for (const auto &formal : source.formals) {
            if (formal.mode != ir::PassingMode::value) fail("reference/resource formals are unsupported");
            if (!primitive_fields(formal.type)) fail("formal must be a primitive scalar/vector");
        }
        for (const auto type : source.return_types)
            if (!primitive_fields(type)) fail("return must be a primitive scalar/vector");
        for (const auto &node : source.body->nodes) {
            if (!primitive_fields(node.type)) fail("matrix/void values are unsupported", node.location, node.id);
            if ((node.kind == ir::NodeKind::unary && !valid_unary(node.unary)) ||
                (node.kind == ir::NodeKind::binary && !valid_binary(node.binary)))
                fail("unknown unary/binary opcode", node.location, node.id, ErrorCode::invalid_program);
            if (!(expression_kind(node.kind) || node.kind == ir::NodeKind::local ||
                  node.kind == ir::NodeKind::construct || node.kind == ir::NodeKind::extract ||
                  node.kind == ir::NodeKind::aggregate_insert || node.kind == ir::NodeKind::aggregate_extract))
                fail("effectful/resource/builtin node is unsupported (kind " +
                         std::to_string(static_cast<unsigned>(node.kind)) + ")",
                     node.location, node.id);
            if (node.kind == ir::NodeKind::intrinsic && !supported_intrinsic(node.intrinsic))
                fail("intrinsic is outside the first-order rule set (operation " +
                         std::to_string(static_cast<unsigned>(node.intrinsic)) + ")",
                     node.location, node.id);
            if (node.kind == ir::NodeKind::cast) {
                if (node.operands[0] >= source.body->nodes.size())
                    fail("invalid cast operand", node.location, node.id, ErrorCode::invalid_program);
                if ((node.type.scalar == ir::ScalarKind::f32) !=
                    (source.body->node(node.operands[0]).type.scalar == ir::ScalarKind::f32))
                    fail("casts crossing the float/integer/boolean boundary are unsupported", node.location, node.id);
            }
        }
        std::unordered_set<ir::NodeId> induction;
        for (const auto &block : source.body->blocks) {
            add_checked(source_statements, block.statements.size(), options.max_generated_statements,
                        "source statement preflight");
            for (const auto &statement : block.statements) {
                switch (statement.kind) {
                case ir::StatementKind::declare_local:
                case ir::StatementKind::assign_local:
                case ir::StatementKind::if_:
                case ir::StatementKind::expression:
                    break;
                case ir::StatementKind::for_:
                    induction.insert(statement.operands[0]);
                    break;
                default:
                    fail("statement is outside pure structured control (kind " +
                             std::to_string(static_cast<unsigned>(statement.kind)) + ")",
                         statement.location);
                }
            }
        }
        for (const auto &block : source.body->blocks)
            for (const auto &s : block.statements)
                if (s.kind == ir::StatementKind::assign_local && induction.contains(s.operands[0]))
                    fail("mutation of a for-loop induction variable is unsupported", s.location, s.operands[0]);
        if (source.returns.size() != 1) {
            if (!source.return_types.empty() || !source.returns.empty())
                fail("only one terminal Callable return is supported",
                     source.returns.empty() ? SourceLocation{} : source.returns.front().location);
        } else {
            const auto &ret = source.returns.front();
            if (ret.block != source.body->entry_block ||
                ret.statement >= source.body->block(ret.block).statements.size() ||
                ret.statement + 1 != source.body->block(ret.block).statements.size())
                fail("early or branch-local Callable returns are unsupported", ret.location);
            sources[id].terminal = &ret;
        }
        check_structure(*source.body);
        for (const auto &call : source.calls) {
            if (!call.callee) fail("call target is empty", call.location, ir::invalid_node, ErrorCode::invalid_program);
            if (!sources[id].calls.emplace(Anchor{call.block, call.statement}, &call).second)
                fail("duplicate call anchor", call.location, ir::invalid_node, ErrorCode::invalid_program);
            try {
                const auto child = preflight(*call.callee, depth + 1);
                sources[id].height = std::max(sources[id].height, 1 + sources[child].height);
            } catch (Failure &error) {
                add_call_context(error, call);
                throw;
            }
        }
        visiting.erase(&source);
        return id;
    }

    OriginId origin(std::uint32_t source, std::uint32_t path, ir::NodeId node, SourceLocation location) {
        if (result.origins.size() >= invalid_origin) fail("source origin index exhausted", location, node);
        const auto id = static_cast<OriginId>(result.origins.size());
        result.origins.push_back({std::move(location), node, source, path});
        return id;
    }
    ValueId value(ir::ScalarKind scalar, RegionId region, OriginId where, std::optional<std::uint32_t> constant = {}) {
        if (result.values.size() >= options.max_normalized_values || result.values.size() >= invalid_value)
            fail("normalized value budget exceeded (limit " + std::to_string(options.max_normalized_values) + ")",
                 result.origins[where].location, result.origins[where].source_node);
        const auto id = static_cast<ValueId>(result.values.size());
        result.values.push_back({scalar, region, where});
        constants.push_back(constant);
        return id;
    }
    RegionId region() {
        if (result.regions.size() >= invalid_region ||
            (result.regions.size() > options.max_generated_statements && !result.regions.empty()))
            fail("normalized region budget exceeded");
        const auto id = static_cast<RegionId>(result.regions.size());
        result.regions.emplace_back();
        return id;
    }
    void append(RegionId target, Instruction instruction, const SourceLocation &location) {
        add_checked(instruction_count, 1, options.max_generated_statements, "normalized instruction", location);
        result.regions[target].instructions.push_back(std::move(instruction));
    }
    std::optional<std::uint32_t> constant_result(const Evaluate &e, ir::ScalarKind type) const {
        if (e.kind == ir::NodeKind::constant) return e.immediate[0];
        if (type == ir::ScalarKind::f32 || e.kind == ir::NodeKind::intrinsic) return {};
        const auto n = arity(e);
        for (std::size_t i = 0; i < n; ++i)
            if (!constants[e.operands[i]] || result.values[e.operands[i]].scalar == ir::ScalarKind::f32) return {};
        const auto a = *constants[e.operands[0]];
        if (e.kind == ir::NodeKind::cast) return type == ir::ScalarKind::bool_ ? std::uint32_t(a != 0) : a;
        if (e.kind == ir::NodeKind::unary) {
            switch (e.unary) {
            case ir::UnaryOp::negate:
                return 0u - a;
            case ir::UnaryOp::logical_not:
                return std::uint32_t(a == 0);
            case ir::UnaryOp::bit_not:
                return ~a;
            }
        }
        if (e.kind != ir::NodeKind::binary) return {};
        const auto b = *constants[e.operands[1]];
        const bool signed_op = result.values[e.operands[0]].scalar == ir::ScalarKind::i32;
        const auto sa = std::bit_cast<std::int32_t>(a), sb = std::bit_cast<std::int32_t>(b);
        switch (e.binary) {
        case ir::BinaryOp::add:
            return a + b;
        case ir::BinaryOp::subtract:
            return a - b;
        case ir::BinaryOp::multiply:
            return a * b;
        case ir::BinaryOp::divide:
        case ir::BinaryOp::modulo:
            if (b == 0 || (signed_op && sa == std::numeric_limits<std::int32_t>::min() && sb == -1)) return {};
            if (signed_op) return static_cast<std::uint32_t>(e.binary == ir::BinaryOp::divide ? sa / sb : sa % sb);
            return e.binary == ir::BinaryOp::divide ? a / b : a % b;
        case ir::BinaryOp::equal:
            return std::uint32_t(a == b);
        case ir::BinaryOp::not_equal:
            return std::uint32_t(a != b);
        case ir::BinaryOp::less:
            return std::uint32_t(signed_op ? sa < sb : a < b);
        case ir::BinaryOp::less_equal:
            return std::uint32_t(signed_op ? sa <= sb : a <= b);
        case ir::BinaryOp::greater:
            return std::uint32_t(signed_op ? sa > sb : a > b);
        case ir::BinaryOp::greater_equal:
            return std::uint32_t(signed_op ? sa >= sb : a >= b);
        case ir::BinaryOp::bit_and:
            return a & b;
        case ir::BinaryOp::bit_or:
            return a | b;
        case ir::BinaryOp::bit_xor:
            return a ^ b;
        case ir::BinaryOp::logical_and:
            return std::uint32_t(a != 0 && b != 0);
        case ir::BinaryOp::logical_or:
            return std::uint32_t(a != 0 || b != 0);
        case ir::BinaryOp::shift_left:
            return a << (b & 31u);
        case ir::BinaryOp::shift_right:
            return a >> (b & 31u);
        }
        return {};
    }
    ValueId emit(RegionId target, ir::ScalarKind scalar, OriginId where, Evaluate instruction) {
        instruction.result = value(scalar, target, where, constant_result(instruction, scalar));
        const auto id = instruction.result;
        append(target, std::move(instruction), result.origins[where].location);
        return id;
    }
    Lanes evaluate(std::uint32_t source, std::uint32_t path, ir::NodeId id, RegionId target,
                   const Environment &environment, std::unordered_map<ir::NodeId, Lanes> &memo) {
        const auto &body = *sources[source].source->body;
        const auto &node = body.node(id);
        if (node.kind == ir::NodeKind::local) {
            const auto found = environment.find(id);
            if (found == environment.end())
                fail("local has no current value version", node.location, id, ErrorCode::invalid_program);
            return found->second;
        }
        if (const auto found = memo.find(id); found != memo.end()) return found->second;
        std::array<Lanes, 4> arguments;
        for (std::size_t i = 0; i < node.operands.size(); ++i)
            if (node.operands[i] != ir::invalid_node)
                arguments[i] = evaluate(source, path, node.operands[i], target, environment, memo);
        Lanes lanes;
        if (node.kind == ir::NodeKind::construct) {
            for (std::size_t i = 0; i < node.type.lanes; ++i) lanes.push_back(arguments[i][0]);
        } else if (node.kind == ir::NodeKind::extract) {
            lanes.push_back(arguments[0][node.index]);
        } else if (node.kind == ir::NodeKind::cast && node.type.scalar == ir::ScalarKind::f32) {
            lanes = arguments[0];
        } else {
            const auto where = origin(source, path, id, node.location);
            for (std::size_t lane = 0; lane < node.type.lanes; ++lane) {
                Evaluate instruction{
                    .kind = node.kind, .unary = node.unary, .binary = node.binary, .intrinsic = node.intrinsic};
                if (node.kind == ir::NodeKind::constant) instruction.immediate[0] = node.immediate[lane];
                for (std::size_t i = 0; i < arguments.size(); ++i)
                    if (!arguments[i].empty()) instruction.operands[i] = arguments[i][lane];
                lanes.push_back(emit(target, node.type.scalar, where, instruction));
            }
        }
        memo.emplace(id, lanes);
        return lanes;
    }
    Lanes evaluate(std::uint32_t source, std::uint32_t path, ir::NodeId id, RegionId target,
                   const Environment &environment) {
        std::unordered_map<ir::NodeId, Lanes> memo;
        return evaluate(source, path, id, target, environment, memo);
    }
    void check_loop_end(const ir::Function &function, const ir::Statement &loop) const {
        // Public Value loads are immutable local snapshots. Raw IR can instead
        // put a mutable expression in the for condition, which native emitters
        // may reevaluate. Do not choose one backend's loop semantics for AD.
        std::unordered_set<ir::NodeId> modified{loop.operands[0]};
        std::unordered_set<ir::BlockId> seen_blocks;
        std::vector<ir::BlockId> blocks{loop.body};
        while (!blocks.empty()) {
            const auto id = blocks.back();
            blocks.pop_back();
            if (!seen_blocks.insert(id).second) continue;
            for (const auto &statement : function.block(id).statements) {
                if (statement.kind == ir::StatementKind::assign_local || statement.kind == ir::StatementKind::for_)
                    modified.insert(statement.operands[0]);
                if (statement.body != ir::invalid_block) blocks.push_back(statement.body);
                if (statement.else_body != ir::invalid_block) blocks.push_back(statement.else_body);
            }
        }
        std::unordered_set<ir::NodeId> seen_nodes;
        std::vector<ir::NodeId> nodes{loop.operands[2]};
        while (!nodes.empty()) {
            const auto id = nodes.back();
            nodes.pop_back();
            if (!seen_nodes.insert(id).second) continue;
            const auto &node = function.node(id);
            if (node.kind == ir::NodeKind::local) {
                if (modified.contains(id))
                    fail("for-loop end depends on a modified local or induction variable; use an immutable snapshot",
                         loop.location, id);
                continue;
            }
            for (auto operand : node.operands)
                if (operand != ir::invalid_node) nodes.push_back(operand);
        }
    }
    std::vector<Lanes> block(std::uint32_t source, std::uint32_t path, ir::BlockId id, RegionId target,
                             Environment &environment, std::size_t depth = 0) {
        const auto &function = *sources[source].source;
        if (depth > structural_depth_limit)
            fail("expanded call/control depth exceeds 512", function.body->block(id).statements.empty()
                                                                ? SourceLocation{}
                                                                : function.body->block(id).statements.front().location);
        std::vector<ir::NodeId> declarations;
        std::vector<Lanes> returns;
        const auto &statements = function.body->block(id).statements;
        for (std::size_t position = 0; position < statements.size(); ++position) {
            const auto &statement = statements[position];
            if (const auto call = sources[source].calls.find({id, position}); call != sources[source].calls.end()) {
                const auto &site = *call->second;
                try {
                    add_checked(result.statistics.expanded_calls, 1, options.max_generated_statements, "expanded call",
                                site.location);
                    if (result.call_frames.size() >= invalid_value) fail("call frame index exhausted", site.location);
                    const auto child_source = source_ids.at(site.callee.get());
                    const auto child_path = static_cast<std::uint32_t>(result.call_frames.size());
                    result.call_frames.push_back({path, child_source, site.location});
                    Environment child;
                    for (std::size_t i = 0; i < site.arguments.size(); ++i)
                        child.emplace(site.callee->formals[i].node,
                                      evaluate(source, path, site.arguments[i].node, target, environment));
                    auto values =
                        block(child_source, child_path, site.callee->body->entry_block, target, child, depth + 1);
                    for (std::size_t i = 0; i < site.results.size(); ++i) {
                        environment[site.results[i]] = std::move(values[i]);
                        declarations.push_back(site.results[i]);
                    }
                } catch (Failure &error) {
                    add_call_context(error, site);
                    throw;
                }
                continue;
            }
            if (const auto *ret = sources[source].terminal; ret && ret->block == id && ret->statement == position) {
                for (auto value : ret->values) returns.push_back(evaluate(source, path, value, target, environment));
                continue;
            }
            switch (statement.kind) {
            case ir::StatementKind::declare_local: {
                const auto local = statement.operands[0];
                Lanes initial;
                if (statement.operands[1] != ir::invalid_node)
                    initial = evaluate(source, path, statement.operands[1], target, environment);
                else {
                    const auto type = function.body->node(local).type;
                    const auto where = origin(source, path, local, statement.location);
                    for (std::size_t i = 0; i < type.lanes; ++i)
                        initial.push_back(emit(target, type.scalar, where, Evaluate{}));
                }
                environment[local] = std::move(initial);
                declarations.push_back(local);
                break;
            }
            case ir::StatementKind::assign_local: {
                auto rhs = evaluate(source, path, statement.operands[1], target, environment);
                environment.at(statement.operands[0]) = std::move(rhs);
                break;
            }
            case ir::StatementKind::expression:
                (void)evaluate(source, path, statement.operands[0], target, environment);
                break;
            case ir::StatementKind::if_: {
                const auto predicate = evaluate(source, path, statement.operands[0], target, environment)[0];
                const auto yes = region(), no = region();
                auto then_environment = environment, else_environment = environment;
                (void)block(source, path, statement.body, yes, then_environment, depth + 1);
                if (statement.else_body != ir::invalid_block)
                    (void)block(source, path, statement.else_body, no, else_environment, depth + 1);
                const auto where = origin(source, path, statement.operands[0], statement.location);
                Conditional condition{.predicate = predicate, .then_region = yes, .else_region = no, .origin = where};
                // Source-local order gives deterministic merges despite hash-map environments.
                std::vector<ir::NodeId> locals;
                for (const auto &[local, unused] : environment) {
                    (void)unused;
                    locals.push_back(local);
                }
                std::sort(locals.begin(), locals.end());
                for (auto local : locals) {
                    auto &joined = environment.at(local);
                    const auto &a = then_environment.at(local), &b = else_environment.at(local);
                    for (std::size_t lane = 0; lane < joined.size(); ++lane) {
                        if (a[lane] == b[lane]) {
                            joined[lane] = a[lane];
                            continue;
                        }
                        const auto known = constants[a[lane]] == constants[b[lane]] ? constants[a[lane]] : std::nullopt;
                        const auto merged = value(result.values[a[lane]].scalar, target, where, known);
                        condition.merges.push_back({merged, a[lane], b[lane]});
                        joined[lane] = merged;
                    }
                }
                append(target, std::move(condition), statement.location);
                break;
            }
            case ir::StatementKind::for_: {
                const auto begin = evaluate(source, path, statement.operands[1], target, environment)[0];
                const auto end = evaluate(source, path, statement.operands[2], target, environment)[0];
                const auto step = evaluate(source, path, statement.operands[3], target, environment)[0];
                if (!constants[begin] || !constants[end] || !constants[step])
                    fail("for-loop bounds must be constant u32 values", statement.location);
                const std::uint64_t first = *constants[begin], stop = *constants[end], stride = *constants[step];
                if (!stride) fail("for-loop step must not be zero", statement.location);
                const auto count = first < stop ? 1 + (stop - 1 - first) / stride : 0;
                if (count && first + count * stride > std::numeric_limits<std::uint32_t>::max())
                    fail("for-loop final induction increment would wrap u32", statement.location);
                if (count > options.max_loop_iterations) fail("per-loop iteration budget exceeded", statement.location);
                add_checked(result.statistics.unrolled_iterations, static_cast<std::size_t>(count),
                            options.max_total_unrolled_iterations, "total unrolled iteration", statement.location);
                const auto where = origin(source, path, statement.operands[0], statement.location);
                for (std::uint64_t iteration = 0; iteration < count; ++iteration) {
                    Evaluate literal;
                    literal.immediate[0] = static_cast<std::uint32_t>(first + iteration * stride);
                    environment[statement.operands[0]] = {emit(target, ir::ScalarKind::u32, where, literal)};
                    (void)block(source, path, statement.body, target, environment, depth + 1);
                }
                environment.erase(statement.operands[0]);
                break;
            }
            default:
                fail("unhandled source statement after purity validation", statement.location, ir::invalid_node,
                     ErrorCode::invalid_program);
            }
        }
        for (auto local : declarations) environment.erase(local);
        return returns;
    }

  public:
    explicit Normalizer(const TransformOptions &limits) : options{limits} {}
    NormalizedFunction run(const std::shared_ptr<const ir::RecordedFunction> &source) {
        if (!source) fail("empty Callable", {}, ir::invalid_node, ErrorCode::invalid_program);
        const auto root = preflight(*source, 0);
        if (auto valid = ir::validate_recorded(*source); !valid) throw Failure{valid.error()};
        // Preserve the original purity, depth and size checks before shared
        // legalization. The normalized scalar algorithm is unchanged.
        const auto lowered = ir::lower_aggregates(source);
        if (lowered != source) {
            auto normalized = Normalizer{options}.run(lowered);
            normalized.statistics.source_nodes = result.statistics.source_nodes;
            return normalized;
        }
        // Check every source loop before expansion, including loops inside an
        // untaken branch or a zero-trip outer loop.
        for (const auto &entry : sources)
            for (const auto &block : entry.source->body->blocks)
                for (const auto &statement : block.statements)
                    if (statement.kind == ir::StatementKind::for_) check_loop_end(*entry.source->body, statement);
        result.statistics.source_functions = sources.size();
        result.entry = region();
        Environment environment;
        for (const auto &formal : source->formals) {
            result.input_leaves.push_back(
                {formal.type, static_cast<std::uint32_t>(result.inputs.size()), formal.type.lanes});
            Lanes lanes;
            const auto where = origin(root, invalid_value, formal.node, source->body->node(formal.node).location);
            for (std::size_t lane = 0; lane < formal.type.lanes; ++lane) {
                const auto input = value(formal.type.scalar, invalid_region, where);
                lanes.push_back(input);
                result.inputs.push_back(input);
            }
            environment.emplace(formal.node, std::move(lanes));
        }
        const auto outputs = block(root, invalid_value, source->body->entry_block, result.entry, environment);
        for (std::size_t i = 0; i < source->return_types.size(); ++i) {
            const auto type = source->return_types[i];
            result.output_leaves.push_back({type, static_cast<std::uint32_t>(result.outputs.size()), type.lanes});
            result.outputs.insert(result.outputs.end(), outputs[i].begin(), outputs[i].end());
        }
        assert(validate_normalized(result).has_value());
        return std::move(result);
    }
};

class NormalizedValidator {
    const NormalizedFunction &function;
    ir::Function types;
    std::vector<bool> available, defined, visited;
    [[noreturn]] void invalid(std::string message, ValueId value = invalid_value) const {
        if (value < function.values.size() && function.values[value].origin < function.origins.size()) {
            const auto &origin = function.origins[function.values[value].origin];
            fail(std::move(message), origin.location, origin.source_node, ErrorCode::invalid_program);
        }
        fail(std::move(message), {}, ir::invalid_node, ErrorCode::invalid_program);
    }
    void use(ValueId value) const {
        if (value >= available.size() || !available[value])
            invalid("normalized value does not dominate its use", value);
    }
    void define(ValueId value, RegionId region, std::vector<ValueId> &locals) {
        if (value >= defined.size() || defined[value])
            invalid("normalized value has an invalid/duplicate definition", value);
        if (function.values[value].defining_region != region)
            invalid("normalized value has the wrong defining region", value);
        defined[value] = available[value] = true;
        locals.push_back(value);
    }
    void walk(RegionId id, std::size_t depth, const std::vector<Merge> *merges = nullptr, bool then_arm = false) {
        if (id >= function.regions.size() || visited[id]) invalid("normalized region is invalid, cyclic or shared");
        if (depth > structural_depth_limit) invalid("normalized control depth exceeds 512");
        visited[id] = true;
        std::vector<ValueId> locals;
        for (const auto &instruction : function.regions[id].instructions) {
            if (const auto *e = std::get_if<Evaluate>(&instruction)) {
                if (!expression_kind(e->kind)) invalid("unsupported normalized expression", e->result);
                if (e->result >= function.values.size()) invalid("invalid normalized expression result");
                if ((e->kind == ir::NodeKind::unary && !valid_unary(e->unary)) ||
                    (e->kind == ir::NodeKind::binary && !valid_binary(e->binary)))
                    invalid("unknown normalized unary/binary opcode", e->result);
                const auto n = arity(*e);
                for (std::size_t i = 0; i < e->operands.size(); ++i) {
                    if (i < n)
                        use(e->operands[i]);
                    else if (e->operands[i] != invalid_value)
                        invalid("unexpected normalized expression operand", e->result);
                }
                ir::Node node{.id = e->result,
                              .kind = e->kind,
                              .type = types.nodes[e->result].type,
                              .operands = e->operands,
                              .immediate = e->immediate,
                              .unary = e->unary,
                              .binary = e->binary,
                              .intrinsic = e->intrinsic};
                if (auto valid = ir::detail::validate_recorded_node_types(types, node); !valid)
                    invalid("normalized expression type mismatch: " + valid.error().message, e->result);
                if (e->kind == ir::NodeKind::intrinsic && !supported_intrinsic(e->intrinsic))
                    invalid("unsupported normalized intrinsic", e->result);
                if (e->kind == ir::NodeKind::cast && (function.values[e->result].scalar == ir::ScalarKind::f32 ||
                                                      function.values[e->operands[0]].scalar == ir::ScalarKind::f32))
                    invalid("normalized float cast must have been eliminated as an identity", e->result);
                define(e->result, id, locals);
            } else {
                const auto &condition = std::get<Conditional>(instruction);
                use(condition.predicate);
                if (function.values[condition.predicate].scalar != ir::ScalarKind::bool_)
                    invalid("normalized condition is not bool", condition.predicate);
                if (condition.origin >= function.origins.size()) invalid("normalized conditional origin is invalid");
                walk(condition.then_region, depth + 1, &condition.merges, true);
                walk(condition.else_region, depth + 1, &condition.merges, false);
                for (const auto &merge : condition.merges) {
                    if (merge.result >= function.values.size()) invalid("invalid normalized merge result");
                    if (function.values[merge.result].scalar != function.values[merge.then_value].scalar ||
                        function.values[merge.result].scalar != function.values[merge.else_value].scalar)
                        invalid("normalized merge type mismatch", merge.result);
                    define(merge.result, id, locals);
                }
            }
        }
        if (merges)
            for (const auto &merge : *merges) use(then_arm ? merge.then_value : merge.else_value);
        else
            for (auto output : function.outputs) use(output);
        for (auto local : locals) available[local] = false;
    }
    void leaves(const std::vector<LeafRange> &leaves, const std::vector<ValueId> &lanes) const {
        std::size_t next = 0;
        for (const auto &leaf : leaves) {
            if (!primitive(leaf.source_type) || leaf.first_lane != next || leaf.lane_count != leaf.source_type.lanes ||
                leaf.lane_count > lanes.size() - std::min(next, lanes.size()))
                invalid("invalid normalized signature leaf");
            for (std::size_t i = 0; i < leaf.lane_count; ++i)
                if (lanes[next + i] >= function.values.size() ||
                    function.values[lanes[next + i]].scalar != leaf.source_type.scalar)
                    invalid("normalized signature lane type mismatch");
            next += leaf.lane_count;
        }
        if (next != lanes.size()) invalid("normalized signature leaves do not cover lanes");
    }

  public:
    explicit NormalizedValidator(const NormalizedFunction &input)
        : function{input}, available(input.values.size()), defined(input.values.size()), visited(input.regions.size()) {
    }
    void run() {
        if (function.entry >= function.regions.size()) invalid("normalized entry region is invalid");
        for (std::size_t i = 0; i < function.call_frames.size(); ++i) {
            const auto &frame = function.call_frames[i];
            if ((frame.parent != invalid_value && frame.parent >= i) ||
                frame.source_function >= function.statistics.source_functions)
                invalid("invalid normalized call frame");
        }
        for (const auto &origin : function.origins)
            if (origin.source_function >= function.statistics.source_functions ||
                (origin.call_path != invalid_value && origin.call_path >= function.call_frames.size()))
                invalid("invalid normalized source origin");
        for (std::size_t i = 0; i < function.values.size(); ++i) {
            const auto &value = function.values[i];
            if (!scalar_kind(value.scalar) || value.origin >= function.origins.size())
                invalid("invalid normalized value metadata");
            types.nodes.push_back(
                ir::Node{.id = static_cast<ir::NodeId>(i), .kind = ir::NodeKind::local, .type = {value.scalar, 1, 1}});
        }
        leaves(function.input_leaves, function.inputs);
        leaves(function.output_leaves, function.outputs);
        std::vector<ValueId> inputs;
        for (auto input : function.inputs) define(input, invalid_region, inputs);
        walk(function.entry, 0);
        if (std::find(defined.begin(), defined.end(), false) != defined.end())
            invalid("normalized value has no definition");
        if (std::find(visited.begin(), visited.end(), false) != visited.end())
            invalid("normalized region is unreachable");
    }
};
} // namespace

std::expected<NormalizedFunction, Error>
normalize_pure_callable(const std::shared_ptr<const ir::RecordedFunction> &source, const TransformOptions &options) {
    try {
        return Normalizer{options}.run(source);
    } catch (const Failure &failure) {
        return std::unexpected(failure.error);
    }
}
std::expected<void, Error> validate_normalized(const NormalizedFunction &function) {
    try {
        NormalizedValidator{function}.run();
        return {};
    } catch (const Failure &failure) {
        return std::unexpected(failure.error);
    }
}
} // namespace runes::ad::detail
