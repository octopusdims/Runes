#include <sstream>
#include "ast2ir.hpp"
#include "ast/statement_payloads.hpp"
#include "ir/validation_stages.hpp"
#include <chrono>
#include <numeric>
#include <unordered_set>

namespace runes::ir::detail {
Node translate_node(const ast::Expression &source) {
    NodeKind kind;
    switch (source.kind) {
    case ast::ExpressionKind::constant:
        kind = NodeKind::constant;
        break;
    case ast::ExpressionKind::local:
        kind = NodeKind::local;
        break;
    case ast::ExpressionKind::unary:
        kind = NodeKind::unary;
        break;
    case ast::ExpressionKind::binary:
        kind = NodeKind::binary;
        break;
    case ast::ExpressionKind::cast:
        kind = NodeKind::cast;
        break;
    case ast::ExpressionKind::construct:
        kind = NodeKind::construct;
        break;
    case ast::ExpressionKind::extract:
        kind = NodeKind::extract;
        break;
    case ast::ExpressionKind::dispatch_id:
        kind = NodeKind::dispatch_id;
        break;
    case ast::ExpressionKind::dispatch_size:
        kind = NodeKind::dispatch_size;
        break;
    case ast::ExpressionKind::thread_id:
        kind = NodeKind::thread_id;
        break;
    case ast::ExpressionKind::threadgroup_id:
        kind = NodeKind::threadgroup_id;
        break;
    case ast::ExpressionKind::threadgroup_size:
        kind = NodeKind::threadgroup_size;
        break;
    case ast::ExpressionKind::stage_input:
        kind = NodeKind::stage_input;
        break;
    case ast::ExpressionKind::vertex_id:
        kind = NodeKind::vertex_id;
        break;
    case ast::ExpressionKind::instance_id:
        kind = NodeKind::instance_id;
        break;
    case ast::ExpressionKind::buffer_size:
        kind = NodeKind::buffer_size;
        break;
    case ast::ExpressionKind::buffer_read:
        kind = NodeKind::buffer_read;
        break;
    case ast::ExpressionKind::uniform_read:
        kind = NodeKind::uniform_read;
        break;
    case ast::ExpressionKind::texture_size:
        kind = NodeKind::texture_size;
        break;
    case ast::ExpressionKind::texture_read:
        kind = NodeKind::texture_read;
        break;
    case ast::ExpressionKind::texture_sample_level:
        kind = NodeKind::texture_sample_level;
        break;
    case ast::ExpressionKind::private_read:
        kind = NodeKind::private_read;
        break;
    case ast::ExpressionKind::shared_read:
        kind = NodeKind::shared_read;
        break;
    case ast::ExpressionKind::atomic_fetch_add:
        kind = NodeKind::atomic_fetch_add;
        break;
    case ast::ExpressionKind::intrinsic:
        kind = NodeKind::intrinsic;
        break;
    case ast::ExpressionKind::bitcast:
        kind = NodeKind::bitcast;
        break;
    case ast::ExpressionKind::trace_closest:
        kind = NodeKind::trace_closest;
        break;
    case ast::ExpressionKind::trace_occluded:
        kind = NodeKind::trace_occluded;
        break;
    case ast::ExpressionKind::trace_result:
        kind = NodeKind::trace_result;
        break;
    case ast::ExpressionKind::subgroup_size:
        kind = NodeKind::subgroup_size;
        break;
    case ast::ExpressionKind::subgroup_lane_id:
        kind = NodeKind::subgroup_lane_id;
        break;
    case ast::ExpressionKind::subgroup_sum:
        kind = NodeKind::subgroup_sum;
        break;
    case ast::ExpressionKind::aggregate_extract:
        kind = NodeKind::aggregate_extract;
        break;
    case ast::ExpressionKind::aggregate_insert:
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
                        .nodes = f.nodes.size() + f.tiles.nodes.size(),
                        .blocks = f.blocks.size(),
                        .parameters = f.parameters.size(),
                        .private_allocations = f.private_allocations.size(),
                        .shared_allocations = f.shared_allocations.size()};
    for (const auto &n : f.nodes)
        if (n.kind == ast::ExpressionKind::local) ++result.locals;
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
            required.texture_count != actual.texture_count ||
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
} // namespace runes::ir::detail

namespace runes::ir::detail {
std::expected<ASTToIRResult, Error> describe_validated_entry(const ast::Function &source, const EntryLayout *layout) {
    ASTToIRResult result;
    try {
        result.layout = entry_layout(source, layout);
        auto signature = std::make_shared<Function>();
        signature->name = source.name;
        signature->entry = source.entry;
        signature->dimensions = source.dimensions;
        signature->block_size = source.block_size;
        signature->parameters = result.layout.parameters;
        if (auto valid = detail::validate_resource_metadata(*signature); !valid) return std::unexpected(valid.error());
        result.function = std::move(signature);
        std::unordered_set<const ast::Function *> seen;
        const auto count = [&](auto &&self, const ast::Function &function) -> void {
            if (!seen.insert(&function).second) return;
            const auto m = detail::measure(function);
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
        count(count, source);
        return result;
    } catch (const ast::detail::Failure &failure) {
        return std::unexpected(failure.error);
    } catch (const std::exception &failure) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = failure.what()});
    }
}
} // namespace runes::ir::detail

namespace runes::ir {
std::expected<ASTToIRResult, Error> describe_entry(const std::shared_ptr<const ast::Function> &source,
                                                   const EntryLayout *layout) {
    if (!source || source->callable)
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "expected a recorded entry"});
    const auto begin = std::chrono::steady_clock::now();
    if (auto valid = ast::validate(*source); !valid) return std::unexpected(valid.error());
    const auto validation_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    auto result = detail::describe_validated_entry(*source, layout);
    if (result) result->diagnostics.record_validation_ms = validation_ms;
    return result;
}
} // namespace runes::ir

namespace runes::ir {
std::string dump_diagnostics(const TranslationDiagnostics &d) {
    std::ostringstream out;
    out << "AST translation: functions=" << d.recorded.functions << " nodes=" << d.recorded.nodes
        << "->" << d.expanded.nodes << " statements=" << d.recorded.statements << "->" << d.expanded.statements
        << " validate_ms=" << d.record_validation_ms << " expand_ms=" << d.expansion_ms
        << " final_validate_ms=" << d.expanded_validation_ms << '\n';
    for (const auto &s : d.expansion_sources) {
        out << "source " << s.function << " hash=" << s.recorded_hash << " calls=" << s.invocations
            << " nodes=" << s.nodes << " statements=" << s.statements << " private=" << s.private_allocations
            << " at " << s.call_site.file << ':' << s.call_site.line << '\n';
        for (const auto &call : s.decisions)
            out << "  " << (call.retained ? "preserve" : "inline") << " ops=" << call.operations << " ("
                << call.reason << ") at " << call.location.file << ':' << call.location.line << '\n';
    }
    return out.str();
}
} // namespace runes::ir
