#include "memory.hpp"
#include "evaluation.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace runes::interpreter::internal {

namespace {
std::expected<Value, Error> evaluate_node(ir::NodeId, LaneContext &);
}

std::expected<Value, Error> evaluate(ir::NodeId id, LaneContext &context) {
    // Leaves have no effects or child expressions to memoize. Read locals
    // afresh so assignments between expression evaluations remain visible.
    const auto kind = context.function->node(id).kind;
    if (kind == ir::NodeKind::constant || kind == ir::NodeKind::local) {
        return evaluate_node(id, context);
    }
    return context.expressions.evaluate(id, [&]() -> std::expected<Value, Error> {
        return evaluate_node(id, context);
    });
}

namespace {
std::expected<Value, Error> evaluate_node(ir::NodeId id, LaneContext &context) {
    const auto &node = context.function->node(id);
    switch (node.kind) {
        case ir::NodeKind::constant: {
            Value result{.type = node.type};
            std::copy(node.immediate.begin(), node.immediate.end(), result.words.begin());
            return result;
        }
        case ir::NodeKind::local:
            if (id >= context.locals.size() || !context.locals[id]) {
                return std::unexpected(node_error(
                    ErrorCode::invalid_program, "read of an uninitialized local", node));
            }
            return *context.locals[id];
        case ir::NodeKind::unary: {
            auto operand = evaluate(node.operands[0], context);
            if (!operand) { return std::unexpected(operand.error()); }
            auto result = *operand;
            result.type = node.type;
            for (std::size_t lane = 0;
                 lane < operand->type.storage_scalar_count(); ++lane) {
                switch (node.unary) {
                    case ir::UnaryOp::negate:
                        if (operand->type.scalar == ir::ScalarKind::f32) {
                            result.words[lane] = std::bit_cast<std::uint32_t>(
                                -std::bit_cast<float>(operand->words[lane]));
                        } else { result.words[lane] = 0u - operand->words[lane]; }
                        break;
                    case ir::UnaryOp::logical_not:
                        result.words[lane] = operand->words[lane] == 0u ? 1u : 0u;
                        break;
                    case ir::UnaryOp::bit_not:
                        result.words[lane] = ~operand->words[lane];
                        break;
                }
            }
            return result;
        }
        case ir::NodeKind::binary: {
            auto lhs = evaluate(node.operands[0], context);
            if (!lhs) { return std::unexpected(lhs.error()); }
            auto rhs = evaluate(node.operands[1], context);
            if (!rhs) { return std::unexpected(rhs.error()); }
            return apply_binary(node, *lhs, *rhs);
        }
        case ir::NodeKind::subgroup_size:
        case ir::NodeKind::subgroup_lane_id:
        case ir::NodeKind::subgroup_sum:
            return std::unexpected(node_error(ErrorCode::unsupported,
                "the interpreter does not emulate native subgroup operations", node));
        case ir::NodeKind::trace_closest:
        case ir::NodeKind::trace_occluded:
        case ir::NodeKind::trace_result:
            return std::unexpected(node_error(ErrorCode::unsupported,
                "hardware ray tracing is not supported by the interpreter", node));
        case ir::NodeKind::bitcast: {
            auto source = evaluate(node.operands[0], context);
            if (!source) { return std::unexpected(source.error()); }
            source->type = node.type;
            return *source;
        }
        case ir::NodeKind::intrinsic: {
            auto lhs = evaluate(node.operands[0], context);
            if (!lhs) { return std::unexpected(lhs.error()); }
            Value rhs;
            if (ir::intrinsic_arity(node.intrinsic) >= 2u) {
                auto value = evaluate(node.operands[1], context);
                if (!value) { return std::unexpected(value.error()); }
                rhs = *value;
            }
            Value addend;
            if (ir::intrinsic_arity(node.intrinsic) == 3u) {
                auto value = evaluate(node.operands[2], context);
                if (!value) { return std::unexpected(value.error()); }
                addend = *value;
            }
            Value result{.type = node.type};
            for (std::size_t lane = 0; lane < node.type.lanes; ++lane) {
                const auto x = std::bit_cast<float>(lhs->words[lane]);
                float value{};
                switch (node.intrinsic) {
                    case ir::IntrinsicOp::sqrt: value = std::sqrt(x); break;
                    case ir::IntrinsicOp::sin: value = std::sin(x); break;
                    case ir::IntrinsicOp::cos: value = std::cos(x); break;
                    case ir::IntrinsicOp::floor: value = std::floor(x); break;
                    case ir::IntrinsicOp::atan2:
                        value = std::atan2(x, std::bit_cast<float>(rhs.words[lane])); break;
                    case ir::IntrinsicOp::acos: value = std::acos(x); break;
                    case ir::IntrinsicOp::exp: value = std::exp(x); break;
                    case ir::IntrinsicOp::pow: value = std::pow(x, std::bit_cast<float>(rhs.words[lane])); break;
                    case ir::IntrinsicOp::exp2: value = std::exp2(x); break;
                    case ir::IntrinsicOp::log2: value = std::log2(x); break;
                    case ir::IntrinsicOp::fma:
                        value = std::fma(x, std::bit_cast<float>(rhs.words[lane]),
                                        std::bit_cast<float>(addend.words[lane])); break;
                    case ir::IntrinsicOp::isfinite:
                        result.words[lane] = std::isfinite(x) ? 1u : 0u; continue;
                    case ir::IntrinsicOp::abs:
                        result.words[lane] = lhs->words[lane] & 0x7fffffffu; continue;
                    case ir::IntrinsicOp::ordered_min:
                        result.words[lane] = std::bit_cast<float>(rhs.words[lane]) < x ? rhs.words[lane] : lhs->words[lane]; continue;
                    case ir::IntrinsicOp::ordered_max:
                        result.words[lane] = std::bit_cast<float>(rhs.words[lane]) > x ? rhs.words[lane] : lhs->words[lane]; continue;
                }
                result.words[lane] = std::bit_cast<std::uint32_t>(value);
            }
            return result;
        }
        case ir::NodeKind::construct: {
            Value result{.type = node.type};
            std::size_t destination = 0u;
            for (std::uint32_t i = 0; i < node.immediate[0]; ++i) {
                auto component_value = evaluate(node.operands[i], context);
                if (!component_value) { return std::unexpected(component_value.error()); }
                for (std::size_t lane = 0;
                     lane < component_value->type.storage_scalar_count(); ++lane) {
                    result.words[destination++] = component_value->words[lane];
                }
                if (node.type.is_matrix()) {
                    destination = static_cast<std::size_t>(i + 1u) *
                                  node.type.column_stride();
                }
            }
            return result;
        }
        case ir::NodeKind::extract: {
            auto vector = evaluate(node.operands[0], context);
            if (!vector) { return std::unexpected(vector.error()); }
            Value result{.type = node.type};
            const auto width = node.type.storage_scalar_count();
            const auto offset = static_cast<std::size_t>(node.index) *
                                (vector->type.is_matrix() ? vector->type.column_stride() : 1u);
            std::copy_n(vector->words.begin() + static_cast<std::ptrdiff_t>(offset),
                        width, result.words.begin());
            return result;
        }
        case ir::NodeKind::dispatch_id:
            return Value{.type = node.type,
                         .words = {component(context.global_id, node.index), 0u, 0u, 0u}};
        case ir::NodeKind::dispatch_size:
            return Value{.type = node.type,
                         .words = {component(context.dispatch, node.index), 0u, 0u, 0u}};
        case ir::NodeKind::thread_id:
            return Value{.type = node.type,
                         .words = {component(context.local_id, node.index), 0u, 0u, 0u}};
        case ir::NodeKind::threadgroup_id:
            return Value{.type = node.type,
                         .words = {component(context.group_id, node.index), 0u, 0u, 0u}};
        case ir::NodeKind::threadgroup_size:
            return Value{.type = node.type,
                         .words = {component(context.group_size, node.index), 0u, 0u, 0u}};
        case ir::NodeKind::stage_input:
        case ir::NodeKind::vertex_id:
        case ir::NodeKind::instance_id:
            return std::unexpected(node_error(
                ErrorCode::unsupported, "graphics IR cannot run in the compute interpreter", node));
        case ir::NodeKind::buffer_size: {
            const auto &buffer = *context.bindings->at(node.index).buffer;
            return Value{.type = node.type,
                         .words = {static_cast<std::uint32_t>(buffer.count), 0u, 0u, 0u}};
        }
        case ir::NodeKind::buffer_read: {
            auto index_value = evaluate(node.operands[0], context);
            if (!index_value) { return std::unexpected(index_value.error()); }
            auto &buffer = *context.bindings->at(node.index).buffer;
            auto index = checked_index(*index_value, buffer.count, node);
            if (!index) { return std::unexpected(index.error()); }
            Value result{.type = node.type};
            std::scoped_lock lock{*buffer.mutex};
            std::memcpy(result.words.data(),
                        buffer.storage.data() + *index * buffer.element_size,
                        std::min(buffer.element_size, sizeof(result.words)));
            return result;
        }
        case ir::NodeKind::uniform_read: {
            auto &uniform = *context.bindings->at(node.index).buffer;
            Value result{.type = node.type};
            std::scoped_lock lock{*uniform.mutex};
            if (node.type.is_bool()) {
                // Host/MSL bools occupy bytes; interpreter components occupy words.
                for (std::size_t lane = 0; lane < node.type.lanes; ++lane) {
                    result.words[lane] = uniform.storage[lane] != std::byte{0} ? 1u : 0u;
                }
            } else {
                std::memcpy(result.words.data(), uniform.storage.data(),
                            std::min(uniform.element_size, sizeof(result.words)));
            }
            return result;
        }
        case ir::NodeKind::texture_size: {
            const auto &texture = *context.bindings->at(node.index).texture;
            const auto value = node.immediate[0] == 0u ? texture.width : texture.height;
            return Value{.type = node.type, .words = {value, 0u, 0u, 0u}};
        }
        case ir::NodeKind::texture_read: {
            auto coordinate = evaluate(node.operands[0], context);
            if (!coordinate) { return std::unexpected(coordinate.error()); }
            auto &texture = *context.bindings->at(node.index).texture;
            const auto x = coordinate->words[0];
            const auto y = coordinate->words[1];
            if (x >= texture.width || y >= texture.height) {
                return std::unexpected(node_error(
                    ErrorCode::out_of_bounds, "texture read is out of bounds", node));
            }
            Value result{.type = node.type};
            const auto offset = (static_cast<std::size_t>(y) * texture.width + x) * sizeof(float4);
            std::scoped_lock lock{*texture.mutex};
            std::memcpy(result.words.data(), texture.storage.data() + offset, sizeof(float4));
            return result;
        }
        case ir::NodeKind::texture_sample_level: {
            auto uv = evaluate(node.operands[0], context);
            if (!uv) { return std::unexpected(uv.error()); }
            auto lod = evaluate(node.operands[1], context);
            if (!lod) { return std::unexpected(lod.error()); }
            if (std::bit_cast<float>(lod->words[0]) != 0.0f) {
                return std::unexpected(node_error(
                    ErrorCode::unsupported,
                    "the v0.1 interpreter only stores mip level zero", node));
            }
            auto &texture = *context.bindings->at(node.index).texture;
            const auto &sampler = *context.bindings->at(node.immediate[0]).sampler;
            const auto input_u = std::bit_cast<float>(uv->words[0]);
            const auto input_v = std::bit_cast<float>(uv->words[1]);
#ifndef NDEBUG
            if (!std::isfinite(input_u) || !std::isfinite(input_v)) {
                return std::unexpected(node_error(
                    ErrorCode::execution_failed, "texture sample coordinates must be finite", node));
            }
#endif
            auto address = [](float value, detail::AddressMode mode) {
                if (mode == detail::AddressMode::repeat) {
                    return value - std::floor(value);
                }
                return std::clamp(value, 0.0f, 1.0f);
            };
            const auto u = address(input_u, sampler.address_u);
            const auto v = address(input_v, sampler.address_v);
            const auto texel_index = [](std::int64_t index, std::uint32_t extent,
                                       detail::AddressMode mode) {
                const auto size = static_cast<std::int64_t>(extent);
                if (mode == detail::AddressMode::repeat) {
                    index %= size;
                    if (index < 0) { index += size; }
                } else {
                    index = std::clamp(index, std::int64_t{0}, size - 1);
                }
                return static_cast<std::uint32_t>(index);
            };
            auto load = [&](std::int64_t x, std::int64_t y) {
                Value value{.type = node.type};
                const auto ix = texel_index(x, texture.width, sampler.address_u);
                const auto iy = texel_index(y, texture.height, sampler.address_v);
                const auto offset = (static_cast<std::size_t>(iy) * texture.width + ix) * sizeof(float4);
                std::memcpy(value.words.data(), texture.storage.data() + offset, sizeof(float4));
                return value;
            };
            std::scoped_lock lock{*texture.mutex};
            if (sampler.filter == detail::Filter::nearest) {
                return load(static_cast<std::int64_t>(static_cast<double>(u) * texture.width),
                            static_cast<std::int64_t>(static_cast<double>(v) * texture.height));
            }
            // Address each contributing texel so repeat filtering crosses the seam.
            const auto fx = static_cast<double>(u) * texture.width - 0.5;
            const auto fy = static_cast<double>(v) * texture.height - 0.5;
            const auto x0 = static_cast<std::int64_t>(std::floor(fx));
            const auto y0 = static_cast<std::int64_t>(std::floor(fy));
            const auto x1 = x0 + 1;
            const auto y1 = y0 + 1;
            const auto tx = static_cast<float>(fx - static_cast<double>(x0));
            const auto ty = static_cast<float>(fy - static_cast<double>(y0));
            const auto p00 = load(x0, y0);
            const auto p10 = load(x1, y0);
            const auto p01 = load(x0, y1);
            const auto p11 = load(x1, y1);
            Value result{.type = node.type};
            for (std::size_t lane = 0; lane < 4u; ++lane) {
                const auto a = std::lerp(std::bit_cast<float>(p00.words[lane]),
                                         std::bit_cast<float>(p10.words[lane]), tx);
                const auto b = std::lerp(std::bit_cast<float>(p01.words[lane]),
                                         std::bit_cast<float>(p11.words[lane]), tx);
                result.words[lane] = std::bit_cast<std::uint32_t>(std::lerp(a, b, ty));
            }
            return result;
        }
        case ir::NodeKind::private_read: {
            auto index_value = evaluate(node.operands[0], context);
            if (!index_value) { return std::unexpected(index_value.error()); }
            const auto index = static_cast<std::size_t>(as_u32(*index_value));
            const auto &allocation = context.private_memory.at(node.index);
            if (index >= allocation.size()) {
                return std::unexpected(node_error(
                    ErrorCode::out_of_bounds, "private array read is out of bounds", node));
            }
            return allocation[index];
        }
        case ir::NodeKind::shared_read: {
            auto index_value = evaluate(node.operands[0], context);
            if (!index_value) { return std::unexpected(index_value.error()); }
            const auto index = static_cast<std::size_t>(as_u32(*index_value));
            const auto &allocation = context.shared->allocations.at(node.index);
            if (index >= allocation.size()) {
                return std::unexpected(node_error(
                    ErrorCode::out_of_bounds, "threadgroup array read is out of bounds", node));
            }
            return allocation[index];
        }
        case ir::NodeKind::atomic_fetch_add: {
            if (context.effects[id]) { return *context.effects[id]; }
            auto index_value = evaluate(node.operands[0], context);
            if (!index_value) { return std::unexpected(index_value.error()); }
            auto increment = evaluate(node.operands[1], context);
            if (!increment) { return std::unexpected(increment.error()); }
            auto &buffer = *context.bindings->at(node.index).buffer;
            auto index = checked_index(*index_value, buffer.count, node);
            if (!index) { return std::unexpected(index.error()); }
            Value previous{.type = node.type};
            std::scoped_lock lock{*buffer.mutex};
            auto *address = buffer.storage.data() + *index * buffer.element_size;
            std::memcpy(previous.words.data(), address, buffer.element_size);
            const auto next = node.type.scalar == ir::ScalarKind::f32
                ? std::bit_cast<std::uint32_t>(std::bit_cast<float>(previous.words[0]) +
                                               std::bit_cast<float>(increment->words[0]))
                : previous.words[0] + increment->words[0];
            std::memcpy(address, &next, sizeof(next));
            context.effects[id] = previous;
            return previous;
        }
        case ir::NodeKind::cast: {
            auto source = evaluate(node.operands[0], context);
            if (!source) { return std::unexpected(source.error()); }
            Value result{.type = node.type};
            for (std::size_t lane = 0; lane < node.type.lanes; ++lane) {
                const auto word = source->words[lane];
                if (source->type.is_integer() && node.type.is_integer()) {
                    result.words[lane] = word;
                    continue;
                }
                long double numeric = 0.0;
                switch (source->type.scalar) {
                    case ir::ScalarKind::bool_: numeric = word == 0u ? 0.0 : 1.0; break;
                    case ir::ScalarKind::i32:
                        numeric = std::bit_cast<std::int32_t>(word); break;
                    case ir::ScalarKind::u32: numeric = word; break;
                    case ir::ScalarKind::f32: numeric = std::bit_cast<float>(word); break;
                    case ir::ScalarKind::void_: break;
                }
#ifndef NDEBUG
                if (source->type.scalar == ir::ScalarKind::f32 && node.type.is_integer()) {
                    numeric = std::trunc(numeric);
                    const auto minimum = node.type.scalar == ir::ScalarKind::i32
                        ? static_cast<long double>(std::numeric_limits<std::int32_t>::min()) : 0.0L;
                    const auto maximum = node.type.scalar == ir::ScalarKind::i32
                        ? static_cast<long double>(std::numeric_limits<std::int32_t>::max())
                        : static_cast<long double>(std::numeric_limits<std::uint32_t>::max());
                    if (!std::isfinite(numeric) || numeric < minimum || numeric > maximum) {
                        return std::unexpected(node_error(
                            ErrorCode::execution_failed,
                            "floating-point value is outside the target integer range", node));
                    }
                }
#endif
                switch (node.type.scalar) {
                    case ir::ScalarKind::bool_:
                        result.words[lane] = numeric == 0.0 ? 0u : 1u; break;
                    case ir::ScalarKind::i32:
                        result.words[lane] = std::bit_cast<std::uint32_t>(
                            static_cast<std::int32_t>(numeric));
                        break;
                    case ir::ScalarKind::u32:
                        result.words[lane] = static_cast<std::uint32_t>(numeric); break;
                    case ir::ScalarKind::f32:
                        result.words[lane] = std::bit_cast<std::uint32_t>(
                            static_cast<float>(numeric));
                        break;
                    case ir::ScalarKind::void_: break;
                }
            }
            return result;
        }
    }
    return std::unexpected(node_error(ErrorCode::unsupported, "unknown IR node", node));
}

}

} // namespace runes::interpreter::internal
