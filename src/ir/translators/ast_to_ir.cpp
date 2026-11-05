#include "ast_to_ir.hpp"
#include "ast/statement_payloads.hpp"
#include "ir/validation_stages.hpp"
#include <chrono>
#include <numeric>
#include <unordered_set>

namespace runes::ir::translation {
Node translate_node(const ast::Node &source) {
    NodeKind kind;
    switch (source.kind) {
    case ast::NodeKind::constant:
        kind = NodeKind::constant;
        break;
    case ast::NodeKind::local:
        kind = NodeKind::local;
        break;
    case ast::NodeKind::unary:
        kind = NodeKind::unary;
        break;
    case ast::NodeKind::binary:
        kind = NodeKind::binary;
        break;
    case ast::NodeKind::cast:
        kind = NodeKind::cast;
        break;
    case ast::NodeKind::construct:
        kind = NodeKind::construct;
        break;
    case ast::NodeKind::extract:
        kind = NodeKind::extract;
        break;
    case ast::NodeKind::dispatch_id:
        kind = NodeKind::dispatch_id;
        break;
    case ast::NodeKind::dispatch_size:
        kind = NodeKind::dispatch_size;
        break;
    case ast::NodeKind::thread_id:
        kind = NodeKind::thread_id;
        break;
    case ast::NodeKind::threadgroup_id:
        kind = NodeKind::threadgroup_id;
        break;
    case ast::NodeKind::threadgroup_size:
        kind = NodeKind::threadgroup_size;
        break;
    case ast::NodeKind::stage_input:
        kind = NodeKind::stage_input;
        break;
    case ast::NodeKind::vertex_id:
        kind = NodeKind::vertex_id;
        break;
    case ast::NodeKind::instance_id:
        kind = NodeKind::instance_id;
        break;
    case ast::NodeKind::buffer_size:
        kind = NodeKind::buffer_size;
        break;
    case ast::NodeKind::buffer_read:
        kind = NodeKind::buffer_read;
        break;
    case ast::NodeKind::uniform_read:
        kind = NodeKind::uniform_read;
        break;
    case ast::NodeKind::texture_size:
        kind = NodeKind::texture_size;
        break;
    case ast::NodeKind::texture_read:
        kind = NodeKind::texture_read;
        break;
    case ast::NodeKind::texture_sample_level:
        kind = NodeKind::texture_sample_level;
        break;
    case ast::NodeKind::private_read:
        kind = NodeKind::private_read;
        break;
    case ast::NodeKind::shared_read:
        kind = NodeKind::shared_read;
        break;
    case ast::NodeKind::atomic_fetch_add:
        kind = NodeKind::atomic_fetch_add;
        break;
    case ast::NodeKind::intrinsic:
        kind = NodeKind::intrinsic;
        break;
    case ast::NodeKind::bitcast:
        kind = NodeKind::bitcast;
        break;
    case ast::NodeKind::trace_closest:
        kind = NodeKind::trace_closest;
        break;
    case ast::NodeKind::trace_occluded:
        kind = NodeKind::trace_occluded;
        break;
    case ast::NodeKind::trace_result:
        kind = NodeKind::trace_result;
        break;
    case ast::NodeKind::subgroup_size:
        kind = NodeKind::subgroup_size;
        break;
    case ast::NodeKind::subgroup_lane_id:
        kind = NodeKind::subgroup_lane_id;
        break;
    case ast::NodeKind::subgroup_sum:
        kind = NodeKind::subgroup_sum;
        break;
    case ast::NodeKind::aggregate_extract:
        kind = NodeKind::aggregate_extract;
        break;
    case ast::NodeKind::aggregate_insert:
        kind = NodeKind::aggregate_insert;
        break;
    default:
        ast::detail::fail("AST expression has no executable operation", source.location);
    }
    return {.id = source.id,
            .kind = kind,
            .type = source.type,
            .operands = source.operands,
            .immediate = source.immediate,
            .index = source.index,
            .unary = source.unary,
            .binary = source.binary,
            .intrinsic = source.intrinsic,
            .immutable = source.immutable,
            .location = source.location};
}
Statement translate_statement(const ast::Statement &source) {
    StatementKind kind;
    switch (source.kind) {
    case ast::StatementKind::declare_local:
        kind = StatementKind::declare_local;
        break;
    case ast::StatementKind::assign_local:
        kind = StatementKind::assign_local;
        break;
    case ast::StatementKind::buffer_write:
        kind = StatementKind::buffer_write;
        break;
    case ast::StatementKind::texture_write:
        kind = StatementKind::texture_write;
        break;
    case ast::StatementKind::private_write:
        kind = StatementKind::private_write;
        break;
    case ast::StatementKind::shared_write:
        kind = StatementKind::shared_write;
        break;
    case ast::StatementKind::set_position:
        kind = StatementKind::set_position;
        break;
    case ast::StatementKind::set_varying:
        kind = StatementKind::set_varying;
        break;
    case ast::StatementKind::set_color:
        kind = StatementKind::set_color;
        break;
    case ast::StatementKind::if_:
        kind = StatementKind::if_;
        break;
    case ast::StatementKind::for_:
        kind = StatementKind::for_;
        break;
    case ast::StatementKind::while_:
        kind = StatementKind::while_;
        break;
    case ast::StatementKind::loop:
        kind = StatementKind::loop;
        break;
    case ast::StatementKind::break_:
        kind = StatementKind::break_;
        break;
    case ast::StatementKind::continue_:
        kind = StatementKind::continue_;
        break;
    case ast::StatementKind::return_:
        kind = StatementKind::return_;
        break;
    case ast::StatementKind::barrier:
        kind = StatementKind::barrier;
        break;
    case ast::StatementKind::expression:
        kind = StatementKind::expression;
        break;
    case ast::StatementKind::tile_dot:
        kind = StatementKind::tile_dot;
        break;
    default:
        ast::detail::fail("AST call/return must be expanded before emitting IR", source.location);
    }
    return {.kind = kind,
            .operands = source.operands,
            .body = source.body,
            .else_body = source.else_body,
            .index = source.index,
            .byte_offset = source.byte_offset,
            .location = source.location};
}
StageMetrics measure(const ast::Function &f) {
    StageMetrics result{.functions = 1,
                        .nodes = f.nodes.size(),
                        .blocks = f.blocks.size(),
                        .parameters = f.parameters.size(),
                        .private_allocations = f.private_allocations.size(),
                        .shared_allocations = f.shared_allocations.size()};
    for (const auto &n : f.nodes)
        if (n.kind == ast::NodeKind::local) ++result.locals;
    for (const auto &b : f.blocks) result.statements += b.statements.size();
    for (const auto &a : f.private_allocations) result.private_bytes += a.element_type.size_bytes() * a.count;
    for (const auto &a : f.shared_allocations) result.shared_bytes += a.element_type.size_bytes() * a.count;
    return result;
}

EntryLayout entry_layout(const ast::Function &source, const EntryLayout *requested) {
    EntryLayout result;
    if (requested)
        result = *requested;
    else {
        result.parameters = source.parameters;
        result.parameter_indices.resize(source.parameters.size());
        std::iota(result.parameter_indices.begin(), result.parameter_indices.end(), 0u);
    }
    if (result.parameter_indices.size() != source.parameters.size())
        ast::detail::fail("AST entry parameter mapping has the wrong size", {}, ErrorCode::invalid_binding);
    for (std::size_t i = 0; i < source.parameters.size(); ++i) {
        const auto index = result.parameter_indices[i];
        if (index >= result.parameters.size())
            ast::detail::fail("AST entry parameter mapping is out of range", {}, ErrorCode::invalid_binding);
        const auto &required = source.parameters[i], &actual = result.parameters[index];
        if (required.kind != actual.kind || required.element_type != actual.element_type ||
            (actual.access != ResourceAccess::read_write && actual.access != required.access))
            ast::detail::fail("AST entry parameter mapping violates a resource contract", {},
                              ErrorCode::invalid_binding);
    }
    result.capture_indices.clear();
    for (const auto &slot : source.captures)
        result.capture_indices.push_back(result.parameter_indices.at(slot.parameter_index));
    if (requested && !requested->capture_indices.empty() && requested->capture_indices != result.capture_indices)
        ast::detail::fail("AST capture mapping disagrees with entry parameters", {}, ErrorCode::invalid_binding);
    return result;
}
} // namespace runes::ir::translation

namespace runes::ir {
std::expected<TranslatedEntry, Error> describe_entry(const std::shared_ptr<const ast::Function> &source,
                                                     const EntryLayout *layout) {
    if (!source || source->callable)
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "expected a recorded entry"});
    TranslatedEntry result;
    const auto begin = std::chrono::steady_clock::now();
    if (auto valid = ast::validate(*source); !valid) return std::unexpected(valid.error());
    result.diagnostics.record_validation_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    try {
        result.layout = translation::entry_layout(*source, layout);
        auto signature = std::make_shared<Function>();
        signature->name = source->name;
        signature->entry = source->entry;
        signature->dimensions = source->dimensions;
        signature->parameters = result.layout.parameters;
        if (auto valid = validation::validate_resource_metadata(*signature); !valid)
            return std::unexpected(valid.error());
        result.function = std::move(signature);
        std::unordered_set<const ast::Function *> seen;
        const auto count = [&](auto &&self, const ast::Function &function) -> void {
            if (!seen.insert(&function).second) return;
            const auto m = translation::measure(function);
            auto &r = result.diagnostics.recorded;
            r.functions += m.functions;
            r.nodes += m.nodes;
            r.locals += m.locals;
            r.blocks += m.blocks;
            r.statements += m.statements;
            r.parameters += m.parameters;
            r.private_allocations += m.private_allocations;
            r.private_bytes += m.private_bytes;
            r.shared_allocations += m.shared_allocations;
            r.shared_bytes += m.shared_bytes;
            for (const auto &call : function.calls) self(self, *call.callee);
        };
        count(count, *source);
        return result;
    } catch (const ast::detail::Failure &failure) {
        return std::unexpected(failure.error);
    } catch (const std::exception &failure) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = failure.what()});
    }
}
} // namespace runes::ir
