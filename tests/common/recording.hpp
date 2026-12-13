#pragma once
#include <runes/runtime/kernel.hpp>
#include <stdexcept>
namespace runes::tests {
template <typename Target, typename Source> Target body_fixture(const Source &source) {
    Target target;
    target.name = source.name;
    target.entry = source.entry;
    target.dimensions = source.dimensions;
    target.block_size = source.block_size;
    target.parameters = source.parameters;
    target.private_allocations = source.private_allocations;
    target.shared_allocations = source.shared_allocations;
    target.entry_block = source.entry_block;
    using Node = typename decltype(target.nodes)::value_type;
    using NK = decltype(Node::kind);
    using SK = decltype(source.nodes.front().kind);
    for (const auto &n : source.nodes) {
        NK kind;
        switch (n.kind) {
        case SK::constant:
            kind = NK::constant;
            break;
        case SK::local:
            kind = NK::local;
            break;
        case SK::unary:
            kind = NK::unary;
            break;
        case SK::binary:
            kind = NK::binary;
            break;
        case SK::cast:
            kind = NK::cast;
            break;
        case SK::construct:
            kind = NK::construct;
            break;
        case SK::extract:
            kind = NK::extract;
            break;
        case SK::dispatch_id:
            kind = NK::dispatch_id;
            break;
        case SK::dispatch_size:
            kind = NK::dispatch_size;
            break;
        case SK::thread_id:
            kind = NK::thread_id;
            break;
        case SK::threadgroup_id:
            kind = NK::threadgroup_id;
            break;
        case SK::threadgroup_size:
            kind = NK::threadgroup_size;
            break;
        case SK::stage_input:
            kind = NK::stage_input;
            break;
        case SK::vertex_id:
            kind = NK::vertex_id;
            break;
        case SK::instance_id:
            kind = NK::instance_id;
            break;
        case SK::buffer_size:
            kind = NK::buffer_size;
            break;
        case SK::buffer_read:
            kind = NK::buffer_read;
            break;
        case SK::uniform_read:
            kind = NK::uniform_read;
            break;
        case SK::texture_size:
            kind = NK::texture_size;
            break;
        case SK::texture_read:
            kind = NK::texture_read;
            break;
        case SK::texture_sample_level:
            kind = NK::texture_sample_level;
            break;
        case SK::private_read:
            kind = NK::private_read;
            break;
        case SK::shared_read:
            kind = NK::shared_read;
            break;
        case SK::atomic_fetch_add:
            kind = NK::atomic_fetch_add;
            break;
        case SK::intrinsic:
            kind = NK::intrinsic;
            break;
        case SK::bitcast:
            kind = NK::bitcast;
            break;
        case SK::trace_closest:
            kind = NK::trace_closest;
            break;
        case SK::trace_occluded:
            kind = NK::trace_occluded;
            break;
        case SK::trace_result:
            kind = NK::trace_result;
            break;
        case SK::subgroup_size:
            kind = NK::subgroup_size;
            break;
        case SK::subgroup_lane_id:
            kind = NK::subgroup_lane_id;
            break;
        case SK::subgroup_sum:
            kind = NK::subgroup_sum;
            break;
        case SK::aggregate_extract:
            kind = NK::aggregate_extract;
            break;
        case SK::aggregate_insert:
            kind = NK::aggregate_insert;
            break;
        default:
            throw std::runtime_error{"fixture has an unsupported expression"};
        }
        target.nodes.push_back(Node{.id = n.id,
                                    .kind = kind,
                                    .type = n.type,
                                    .operands = n.operands,
                                    .immediate = n.immediate,
                                    .index = n.index,
                                    .unary = n.unary,
                                    .binary = n.binary,
                                    .intrinsic = n.intrinsic,
                                    .immutable = n.immutable,
                                    .location = n.location});
    }
    using Statement = typename decltype(target.blocks.front().statements)::value_type;
    using TK = decltype(Statement::kind);
    using SS = decltype(source.blocks.front().statements.front().kind);
    for (const auto &b : source.blocks) {
        target.blocks.push_back({.id = b.id});
        for (const auto &st : b.statements) {
            TK kind;
            switch (st.kind) {
            case SS::declare_local:
                kind = TK::declare_local;
                break;
            case SS::assign_local:
                kind = TK::assign_local;
                break;
            case SS::buffer_write:
                kind = TK::buffer_write;
                break;
            case SS::texture_write:
                kind = TK::texture_write;
                break;
            case SS::private_write:
                kind = TK::private_write;
                break;
            case SS::shared_write:
                kind = TK::shared_write;
                break;
            case SS::set_position:
                kind = TK::set_position;
                break;
            case SS::set_varying:
                kind = TK::set_varying;
                break;
            case SS::set_color:
                kind = TK::set_color;
                break;
            case SS::if_:
                kind = TK::if_;
                break;
            case SS::for_:
                kind = TK::for_;
                break;
            case SS::while_:
                kind = TK::while_;
                break;
            case SS::loop:
                kind = TK::loop;
                break;
            case SS::break_:
                kind = TK::break_;
                break;
            case SS::continue_:
                kind = TK::continue_;
                break;
            case SS::return_:
                kind = TK::return_;
                break;
            case SS::barrier:
                kind = TK::barrier;
                break;
            case SS::expression:
                kind = TK::expression;
                break;
            case SS::tile_dot:
                kind = TK::tile_dot;
                break;
            default:
                throw std::runtime_error{"fixture contains a call or return payload"};
            }
            target.blocks.back().statements.push_back(Statement{.kind = kind,
                                                                .operands = st.operands,
                                                                .body = st.body,
                                                                .else_body = st.else_body,
                                                                .index = st.index,
                                                                .byte_offset = st.byte_offset,
                                                                .location = st.location});
        }
    }
    for (const auto &d : source.tile_dots)
        target.tile_dots.push_back(
            {d.shared_a, d.shared_b, d.private_output, d.m, d.n, d.k, d.group_size, d.fp16_inputs});
    return target;
}
inline ast::Function ast_fixture(const ir::Function &source) { return body_fixture<ast::Function>(source); }
inline ir::Function ir_fixture(const ast::Function &source) { return body_fixture<ir::Function>(source); }
template <typename Definition> Kernel entry(const Definition &kernel) {
    if constexpr (requires { kernel.build_error(); })
        if (kernel.build_error()) throw std::runtime_error{kernel.build_error()->describe()};
    auto result = Kernel::create(kernel.recording());
    if (!result) throw std::runtime_error{result.error().describe()};
    return std::move(*result);
}
template <typename Definition> std::shared_ptr<const ir::Function> executable_ptr(const Definition &kernel) {
    if constexpr (requires { kernel.ir_ptr(); })
        return kernel.ir_ptr();
    else {
        auto result = ir::lower_entry(kernel.ast_ptr());
        if (!result) throw std::runtime_error{result.error().describe()};
        return std::move(result->function);
    }
}
template <typename Definition> ir::Function executable(const Definition &kernel) { return *executable_ptr(kernel); }
template <typename Definition> std::string dump_executable(const Definition &kernel) {
    return ir::dump(*executable_ptr(kernel));
}
template <typename Definition> std::vector<CaptureBinding> bindings(const Definition &kernel) {
    if constexpr (requires { kernel.captures(); })
        return kernel.captures();
    else
        return entry(kernel).captures();
}
template <typename Definition> PreparationDiagnostics preparation(const Definition &kernel) {
    if constexpr (requires { kernel.preparation_diagnostics(); })
        return kernel.preparation_diagnostics();
    else {
        auto prepared = entry(kernel);
        (void)prepared.ir_ptr();
        return prepared.preparation_diagnostics();
    }
}
} // namespace runes::test
