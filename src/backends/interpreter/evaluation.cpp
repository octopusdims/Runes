#include "memory.hpp"
#include "../texture_sampling.hpp"
#include "evaluation.hpp"
#include "trace.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace runes::interpreter::detail {

namespace {
std::expected<Value, Error> evaluate_node(const ir::Node &, LaneContext &);
}

std::expected<Value, Error> evaluate(ir::NodeId id, LaneContext &context) {
    const auto &node = context.function->node(id);
    switch (node.kind) {
    // Read cheap leaves directly. Shared resource reads are memoized only
    // for the duration of the current expression.
    case ir::NodeKind::constant:
    case ir::NodeKind::local:
    case ir::NodeKind::dispatch_id:
    case ir::NodeKind::dispatch_size:
    case ir::NodeKind::thread_id:
    case ir::NodeKind::threadgroup_id:
    case ir::NodeKind::threadgroup_size:
    case ir::NodeKind::buffer_size:
    case ir::NodeKind::texture_size:
        return evaluate_node(node, context);
    default:
        return context.expressions.evaluate(id, [&] { return evaluate_node(node, context); },
                                            context.expression_uses.empty() || context.expression_uses[id] > 1);
    }
}

namespace {
std::expected<Value, Error> evaluate_node(const ir::Node &node, LaneContext &context) {
    const auto id = node.id;
    switch (node.kind) {
    case ir::NodeKind::constant: {
        auto result = zero(node.type);
        std::copy(node.immediate.begin(), node.immediate.end(), result.words.begin());
        return result;
    }
    case ir::NodeKind::local:
        if (id >= context.locals.size() || !context.locals[id]) {
            return std::unexpected(node_error(ErrorCode::invalid_program, "read of an uninitialized local", node));
        }
        return *context.locals[id];
    case ir::NodeKind::unary: {
        auto operand = evaluate(node.operands[0], context);
        if (!operand) {
            return std::unexpected(operand.error());
        }
        auto result = *operand;
        result.type = node.type;
        for (std::size_t lane = 0; lane < operand->type.storage_scalar_count(); ++lane) {
            switch (node.unary) {
            case runes::UnaryOp::negate:
                if (operand->type.scalar == runes::ScalarKind::f32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(-std::bit_cast<float>(operand->words[lane]));
                } else {
                    result.words[lane] = 0u - operand->words[lane];
                }
                break;
            case runes::UnaryOp::logical_not:
                result.words[lane] = operand->words[lane] == 0u ? 1u : 0u;
                break;
            case runes::UnaryOp::bit_not:
                result.words[lane] = ~operand->words[lane];
                break;
            }
        }
        return result;
    }
    case ir::NodeKind::binary: {
        auto lhs = evaluate(node.operands[0], context);
        if (!lhs) {
            return std::unexpected(lhs.error());
        }
        auto rhs = evaluate(node.operands[1], context);
        if (!rhs) {
            return std::unexpected(rhs.error());
        }
        return apply_binary(node, *lhs, *rhs);
    }
    case ir::NodeKind::subgroup_size:
    case ir::NodeKind::subgroup_lane_id:
    case ir::NodeKind::subgroup_sum:
        return std::unexpected(
            node_error(ErrorCode::unsupported, "the interpreter does not emulate native subgroup operations", node));
    case ir::NodeKind::trace_closest:
    case ir::NodeKind::trace_occluded:
    case ir::NodeKind::trace_result:
        return std::unexpected(
            node_error(ErrorCode::unsupported, "hardware ray tracing is not supported by the interpreter", node));
    case ir::NodeKind::bitcast: {
        auto source = evaluate(node.operands[0], context);
        if (!source) {
            return std::unexpected(source.error());
        }
        source->type = node.type;
        return *source;
    }
    case ir::NodeKind::intrinsic: {
        auto lhs = evaluate(node.operands[0], context);
        if (!lhs) {
            return std::unexpected(lhs.error());
        }
        Value rhs;
        if (runes::intrinsic_arity(node.intrinsic) >= 2u) {
            auto value = evaluate(node.operands[1], context);
            if (!value) {
                return std::unexpected(value.error());
            }
            rhs = *value;
        }
        Value addend;
        if (runes::intrinsic_arity(node.intrinsic) == 3u) {
            auto value = evaluate(node.operands[2], context);
            if (!value) {
                return std::unexpected(value.error());
            }
            addend = *value;
        }
        auto result = zero(node.type);
        for (std::size_t lane = 0; lane < node.type.lanes; ++lane) {
            const auto x = std::bit_cast<float>(lhs->words[lane]);
            float value{};
            switch (node.intrinsic) {
            case runes::IntrinsicOp::sqrt:
                value = std::sqrt(x);
                break;
            case runes::IntrinsicOp::sin:
                value = std::sin(x);
                break;
            case runes::IntrinsicOp::cos:
                value = std::cos(x);
                break;
            case runes::IntrinsicOp::floor:
                value = std::floor(x);
                break;
            case runes::IntrinsicOp::atan2:
                value = std::atan2(x, std::bit_cast<float>(rhs.words[lane]));
                break;
            case runes::IntrinsicOp::acos:
                value = std::acos(x);
                break;
            case runes::IntrinsicOp::exp:
                value = std::exp(x);
                break;
            case runes::IntrinsicOp::pow:
                value = std::pow(x, std::bit_cast<float>(rhs.words[lane]));
                break;
            case runes::IntrinsicOp::exp2:
                value = std::exp2(x);
                break;
            case runes::IntrinsicOp::log2:
                value = std::log2(x);
                break;
            case runes::IntrinsicOp::fma:
                value = std::fma(x, std::bit_cast<float>(rhs.words[lane]), std::bit_cast<float>(addend.words[lane]));
                break;
            case runes::IntrinsicOp::isfinite:
                result.words[lane] = std::isfinite(x) ? 1u : 0u;
                continue;
            case runes::IntrinsicOp::abs:
                result.words[lane] = lhs->words[lane] & 0x7fffffffu;
                continue;
            case runes::IntrinsicOp::ordered_min:
                result.words[lane] = std::bit_cast<float>(rhs.words[lane]) < x ? rhs.words[lane] : lhs->words[lane];
                continue;
            case runes::IntrinsicOp::ordered_max:
                result.words[lane] = std::bit_cast<float>(rhs.words[lane]) > x ? rhs.words[lane] : lhs->words[lane];
                continue;
            }
            result.words[lane] = std::bit_cast<std::uint32_t>(value);
        }
        return result;
    }
    case ir::NodeKind::construct: {
        auto result = zero(node.type);
        std::size_t destination = 0u;
        for (std::uint32_t i = 0; i < node.immediate[0]; ++i) {
            auto component_value = evaluate(node.operands[i], context);
            if (!component_value) {
                return std::unexpected(component_value.error());
            }
            for (std::size_t lane = 0; lane < component_value->type.storage_scalar_count(); ++lane) {
                result.words[destination++] = component_value->words[lane];
            }
            if (node.type.is_matrix()) {
                destination = static_cast<std::size_t>(i + 1u) * node.type.column_stride();
            }
        }
        return result;
    }
    case ir::NodeKind::extract: {
        auto vector = evaluate(node.operands[0], context);
        if (!vector) {
            return std::unexpected(vector.error());
        }
        auto result = zero(node.type);
        const auto width = node.type.storage_scalar_count();
        const auto offset =
            static_cast<std::size_t>(node.index) * (vector->type.is_matrix() ? vector->type.column_stride() : 1u);
        std::copy_n(vector->words.begin() + static_cast<std::ptrdiff_t>(offset), width, result.words.begin());
        return result;
    }
    case ir::NodeKind::dispatch_id:
        return Value{.type = node.type, .words = {component(context.global_id, node.index), 0u, 0u, 0u}};
    case ir::NodeKind::dispatch_size:
        return Value{.type = node.type, .words = {component(context.dispatch, node.index), 0u, 0u, 0u}};
    case ir::NodeKind::thread_id:
        return Value{.type = node.type, .words = {component(context.local_id, node.index), 0u, 0u, 0u}};
    case ir::NodeKind::threadgroup_id:
        return Value{.type = node.type, .words = {component(context.group_id, node.index), 0u, 0u, 0u}};
    case ir::NodeKind::threadgroup_size:
        return Value{.type = node.type, .words = {component(context.group_size, node.index), 0u, 0u, 0u}};
    case ir::NodeKind::stage_input:
    case ir::NodeKind::vertex_id:
    case ir::NodeKind::instance_id:
        return std::unexpected(
            node_error(ErrorCode::unsupported, "graphics IR cannot run in the compute interpreter", node));
    case ir::NodeKind::aggregate_extract:
    case ir::NodeKind::aggregate_insert:
        return std::unexpected(node_error(ErrorCode::invalid_program, "aggregate operation was not legalized", node));
    case ir::NodeKind::buffer_size: {
        const auto &buffer = *context.bindings->at(node.index).buffer;
        return Value{.type = node.type, .words = {static_cast<std::uint32_t>(buffer.count), 0u, 0u, 0u}};
    }
    case ir::NodeKind::buffer_read: {
        auto index_value = evaluate(node.operands[0], context);
        if (!index_value) {
            return std::unexpected(index_value.error());
        }
        auto &buffer = *context.bindings->at(node.index).buffer;
        auto index = checked_index(*index_value, buffer.count, node);
        if (!index) {
            return std::unexpected(index.error());
        }
        auto result = zero(node.type);
        std::scoped_lock lock{*buffer.mutex};
        std::memcpy(result.words.data(), buffer.storage.data() + *index * buffer.element_size + node.immediate[0],
                    node.type.size_bytes());
        if (context.trace) trace_value(context, node.location, "buffer.read", node.index, result, &*index_value);
        return result;
    }
    case ir::NodeKind::uniform_read: {
        const auto &binding = context.bindings->at(node.index);
        auto result = zero(node.type);
        if (!binding.value.empty()) {
            std::memcpy(result.words.data(), binding.value.data() + node.immediate[0], node.type.size_bytes());
            if (context.trace) trace_value(context, node.location, "uniform.read", node.index, result);
            return result;
        }
        auto &uniform = *binding.buffer;
        std::scoped_lock lock{*uniform.mutex};
        if (node.type.is_bool() && !node.immediate[2]) {
            // Host/MSL bools occupy bytes; interpreter components occupy words.
            for (std::size_t lane = 0; lane < node.type.lanes; ++lane) {
                result.words[lane] = uniform.storage[lane] != std::byte{0} ? 1u : 0u;
            }
        } else {
            std::memcpy(result.words.data(), uniform.storage.data() + node.immediate[0], node.type.size_bytes());
        }
        if (context.trace) trace_value(context, node.location, "uniform.read", node.index, result);
        return result;
    }
    case ir::NodeKind::texture_size: {
        const auto &texture = *context.bindings->at(node.index).texture;
        const auto value = node.immediate[0] == 0u ? texture.width : texture.height;
        return Value{.type = node.type, .words = {value, 0u, 0u, 0u}};
    }
    case ir::NodeKind::texture_read: {
        auto coordinate = evaluate(node.operands[0], context);
        if (!coordinate) {
            return std::unexpected(coordinate.error());
        }
        auto &texture = *context.bindings->at(node.index).texture;
        const auto x = coordinate->words[0];
        const auto y = coordinate->words[1];
        if (x >= texture.width || y >= texture.height) {
            return std::unexpected(node_error(ErrorCode::out_of_bounds, "texture read is out of bounds", node));
        }
        auto result = zero(node.type);
        const auto offset = (static_cast<std::size_t>(y) * texture.width + x) * sizeof(float4);
        std::scoped_lock lock{*texture.mutex};
        std::memcpy(result.words.data(), texture.storage.data() + offset, sizeof(float4));
        if (context.trace) trace_value(context, node.location, "texture.read", node.index, result, &*coordinate);
        return result;
    }
    case ir::NodeKind::texture_sample_level: {
        auto uv = evaluate(node.operands[0], context);
        if (!uv) {
            return std::unexpected(uv.error());
        }
        auto lod = evaluate(node.operands[1], context);
        if (!lod) {
            return std::unexpected(lod.error());
        }
        const auto &binding = context.bindings->at(node.index);
        std::uint32_t slot = 0;
        if (!binding.table.empty()) {
            auto index = evaluate(node.operands[2], context);
            if (!index) return std::unexpected(index.error());
            slot = as_u32(*index);
            if (slot >= binding.table.size())
                return std::unexpected(node_error(ErrorCode::out_of_bounds, "texture table index out of bounds", node));
        }
        const auto &texture = binding.table.empty() ? *binding.texture : binding.table[slot];
        const auto &sampler = *context.bindings->at(node.immediate[0]).sampler;
        const auto u = std::bit_cast<float>(uv->words[0]);
        const auto v = std::bit_cast<float>(uv->words[1]);
        const auto level = std::bit_cast<float>(lod->words[0]);
        if (!std::isfinite(u) || !std::isfinite(v) || !std::isfinite(level))
            return std::unexpected(node_error(ErrorCode::execution_failed,
                                              "texture sample coordinates must be finite, including LOD", node));
        std::scoped_lock lock{*texture.mutex};
        float lanes[4];
        runes::detail::sample_rgba(texture.storage.data(), texture.width, texture.height, texture.mip_count,
                                   u, v, level, sampler.address_u == rhi::AddressMode::repeat,
                                   sampler.address_v == rhi::AddressMode::repeat, sampler.filter == rhi::Filter::linear,
                                   sampler.mip_filter == rhi::Filter::linear, lanes);
        auto result = zero(node.type);
        std::memcpy(result.words.data(), lanes, sizeof(lanes));
        if (context.trace) trace_value(context, node.location, "texture.sample", node.index, result, &*uv);
        return result;
    }
    case ir::NodeKind::private_read:
    case ir::NodeKind::shared_read: {
        auto index_value = evaluate(node.operands[0], context);
        if (!index_value) {
            return std::unexpected(index_value.error());
        }
        const auto index = static_cast<std::size_t>(as_u32(*index_value));
        const bool shared = node.kind == ir::NodeKind::shared_read;
        const auto &allocation = shared ? context.shared->allocations.at(node.index)
                                        : context.private_memory.at(node.index);
        if (index >= allocation.size()) {
            return std::unexpected(
                node_error(ErrorCode::out_of_bounds, shared ? "threadgroup array read is out of bounds"
                                                          : "private array read is out of bounds", node));
        }
        if (context.trace) trace_value(context, node.location, shared ? "shared.read" : "private.read",
                                       node.index, allocation[index], &*index_value);
        return allocation[index];
    }
    case ir::NodeKind::atomic_fetch_add: {
        if (context.effects[id]) {
            return *context.effects[id];
        }
        auto index_value = evaluate(node.operands[0], context);
        if (!index_value) {
            return std::unexpected(index_value.error());
        }
        auto increment = evaluate(node.operands[1], context);
        if (!increment) {
            return std::unexpected(increment.error());
        }
        auto &buffer = *context.bindings->at(node.index).buffer;
        auto index = checked_index(*index_value, buffer.count, node);
        if (!index) {
            return std::unexpected(index.error());
        }
        Value previous{.type = node.type};
        std::scoped_lock lock{*buffer.mutex};
        auto *address = buffer.storage.data() + *index * buffer.element_size;
        std::memcpy(previous.words.data(), address, buffer.element_size);
        const auto next = node.type.scalar == runes::ScalarKind::f32
                              ? std::bit_cast<std::uint32_t>(std::bit_cast<float>(previous.words[0]) +
                                                             std::bit_cast<float>(increment->words[0]))
                              : previous.words[0] + increment->words[0];
        std::memcpy(address, &next, sizeof(next));
        context.effects[id] = previous;
        if (context.trace) trace_value(context, node.location, "atomic.fetch_add", node.index, previous, &*index_value);
        return previous;
    }
    case ir::NodeKind::cast: {
        auto source = evaluate(node.operands[0], context);
        if (!source) {
            return std::unexpected(source.error());
        }
        auto result = zero(node.type);
        for (std::size_t lane = 0; lane < node.type.lanes; ++lane) {
            const auto word = source->words[lane];
            if (source->type.is_integer() && node.type.is_integer()) {
                result.words[lane] = word;
                continue;
            }
            long double numeric = 0.0;
            switch (source->type.scalar) {
            case runes::ScalarKind::bool_:
                numeric = word == 0u ? 0.0 : 1.0;
                break;
            case runes::ScalarKind::i32:
                numeric = std::bit_cast<std::int32_t>(word);
                break;
            case runes::ScalarKind::u32:
                numeric = word;
                break;
            case runes::ScalarKind::f32:
                numeric = std::bit_cast<float>(word);
                break;
            case runes::ScalarKind::void_:
                break;
            }
#ifndef NDEBUG
            if (source->type.scalar == runes::ScalarKind::f32 && node.type.is_integer()) {
                numeric = std::trunc(numeric);
                const auto minimum = node.type.scalar == runes::ScalarKind::i32
                                         ? static_cast<long double>(std::numeric_limits<std::int32_t>::min())
                                         : 0.0L;
                const auto maximum = node.type.scalar == runes::ScalarKind::i32
                                         ? static_cast<long double>(std::numeric_limits<std::int32_t>::max())
                                         : static_cast<long double>(std::numeric_limits<std::uint32_t>::max());
                if (!std::isfinite(numeric) || numeric < minimum || numeric > maximum) {
                    return std::unexpected(node_error(
                        ErrorCode::execution_failed, "floating-point value is outside the target integer range", node));
                }
            }
#endif
            switch (node.type.scalar) {
            case runes::ScalarKind::bool_:
                result.words[lane] = numeric == 0.0 ? 0u : 1u;
                break;
            case runes::ScalarKind::i32:
                result.words[lane] = std::bit_cast<std::uint32_t>(static_cast<std::int32_t>(numeric));
                break;
            case runes::ScalarKind::u32:
                result.words[lane] = static_cast<std::uint32_t>(numeric);
                break;
            case runes::ScalarKind::f32:
                result.words[lane] = std::bit_cast<std::uint32_t>(static_cast<float>(numeric));
                break;
            case runes::ScalarKind::void_:
                break;
            }
        }
        return result;
    }
    }
    return std::unexpected(node_error(ErrorCode::unsupported, "unknown IR node", node));
}

} // namespace

} // namespace runes::interpreter::detail
