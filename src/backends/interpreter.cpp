#include <runes/interpreter.hpp>
#include "../ir/evaluation_cache.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <cmath>
#include <optional>
#include <utility>
#include <condition_variable>
#include <deque>
#include <thread>

namespace runes::interpreter {
namespace {

struct Value {
    ir::Type type{};
    std::array<std::uint32_t, 16> words{};
};

[[nodiscard]] Value zero(ir::Type type) { return Value{.type = type}; }
[[nodiscard]] bool as_bool(const Value &value) { return value.words[0] != 0u; }
[[nodiscard]] std::uint32_t as_u32(const Value &value) { return value.words[0]; }

[[nodiscard]] Error node_error(ErrorCode code, std::string message,
                               const ir::Node &node) {
    return Error{.code = code,
                 .message = std::move(message),
                 .location = node.location,
                 .node_id = node.id};
}

struct GroupMemory {
    std::vector<std::vector<Value>> allocations;
};

struct LaneContext {
    const ir::Function *function{nullptr};
    const std::vector<detail::ResourceBinding> *bindings{nullptr};
    DispatchSize dispatch{};
    ThreadgroupSize group_size{};
    DispatchSize global_id{};
    DispatchSize local_id{};
    DispatchSize group_id{};
    GroupMemory *shared{nullptr};
    std::vector<std::vector<Value>> private_memory;
    std::vector<std::optional<Value>> locals;
    std::vector<std::optional<Value>> effects;
    ir::detail::EvaluationCache<std::expected<Value, Error>> expressions;
    std::uint64_t loop_iterations{0};
};

[[nodiscard]] std::uint32_t component(const DispatchSize &size, std::uint32_t index) {
    if (index == 0u) { return size.x; }
    if (index == 1u) { return size.y; }
    return size.z;
}

[[nodiscard]] std::expected<Value, Error> evaluate(ir::NodeId id, LaneContext &context);
[[nodiscard]] std::expected<Value, Error> evaluate_node(ir::NodeId id, LaneContext &context);

[[nodiscard]] std::expected<std::size_t, Error>
checked_index(const Value &index, const detail::BufferState &buffer,
              const ir::Node &node) {
    const auto i = static_cast<std::size_t>(as_u32(index));
    if (i >= buffer.count) {
        return std::unexpected(node_error(
            ErrorCode::out_of_bounds,
            "buffer access at index " + std::to_string(i) +
                " exceeds size " + std::to_string(buffer.count),
            node));
    }
    return i;
}

template<typename Predicate>
[[nodiscard]] bool compare_typed(ir::ScalarKind kind, std::uint32_t lhs,
                                 std::uint32_t rhs, Predicate predicate) {
    switch (kind) {
        case ir::ScalarKind::i32:
            return predicate(std::bit_cast<std::int32_t>(lhs),
                             std::bit_cast<std::int32_t>(rhs));
        case ir::ScalarKind::u32: return predicate(lhs, rhs);
        case ir::ScalarKind::f32:
            return predicate(std::bit_cast<float>(lhs), std::bit_cast<float>(rhs));
        case ir::ScalarKind::bool_: return predicate(lhs != 0u, rhs != 0u);
        case ir::ScalarKind::void_: return false;
    }
    return false;
}

[[nodiscard]] std::expected<Value, Error>
apply_binary(const ir::Node &node, const Value &lhs, const Value &rhs) {
    Value result{.type = node.type};
    const auto input_type = lhs.type;
    const auto stride = input_type.column_stride();
    if (node.binary == ir::BinaryOp::multiply && input_type.is_matrix()) {
        const auto n = static_cast<std::size_t>(input_type.columns);
        for (std::size_t column = 0; column < n; ++column) {
            for (std::size_t row = 0; row < n; ++row) {
                float sum = 0.0f;
                for (std::size_t k = 0; k < n; ++k) {
                    const auto a = std::bit_cast<float>(lhs.words[k * stride + row]);
                    const auto b = std::bit_cast<float>(rhs.words[column * stride + k]);
                    sum += a * b;
                }
                result.words[column * stride + row] = std::bit_cast<std::uint32_t>(sum);
            }
        }
        return result;
    }
    for (std::size_t column = 0; column < input_type.columns; ++column) {
      for (std::size_t row = 0; row < input_type.lanes; ++row) {
        const auto lane = column * stride + row;
        const auto a = lhs.words[lane];
        const auto b = rhs.words[lane];
        if (input_type.scalar == ir::ScalarKind::i32 &&
            (node.binary == ir::BinaryOp::divide || node.binary == ir::BinaryOp::modulo) &&
            a == 0x80000000u && b == 0xffffffffu) {
            return std::unexpected(node_error(
                ErrorCode::execution_failed, "signed integer division or modulo overflows i32", node));
        }
        switch (node.binary) {
            case ir::BinaryOp::shift_left: result.words[lane] = a << (b & 31u); break;
            case ir::BinaryOp::shift_right: result.words[lane] = a >> (b & 31u); break;
            case ir::BinaryOp::add:
                if (input_type.scalar == ir::ScalarKind::f32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<float>(a) + std::bit_cast<float>(b));
                } else { result.words[lane] = a + b; }
                break;
            case ir::BinaryOp::subtract:
                if (input_type.scalar == ir::ScalarKind::f32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<float>(a) - std::bit_cast<float>(b));
                } else { result.words[lane] = a - b; }
                break;
            case ir::BinaryOp::multiply:
                if (input_type.scalar == ir::ScalarKind::f32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<float>(a) * std::bit_cast<float>(b));
                } else { result.words[lane] = a * b; }
                break;
            case ir::BinaryOp::divide:
                if (input_type.scalar == ir::ScalarKind::f32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<float>(a) / std::bit_cast<float>(b));
                } else if (b == 0u) {
                    return std::unexpected(node_error(
                        ErrorCode::execution_failed, "integer division by zero", node));
                } else if (input_type.scalar == ir::ScalarKind::i32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<std::int32_t>(a) / std::bit_cast<std::int32_t>(b));
                } else { result.words[lane] = a / b; }
                break;
            case ir::BinaryOp::modulo:
                if (b == 0u) {
                    return std::unexpected(node_error(
                        ErrorCode::execution_failed, "integer modulo by zero", node));
                }
                if (input_type.scalar == ir::ScalarKind::i32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<std::int32_t>(a) % std::bit_cast<std::int32_t>(b));
                } else { result.words[lane] = a % b; }
                break;
            case ir::BinaryOp::equal:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::equal_to<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::not_equal:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::not_equal_to<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::less:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::less<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::less_equal:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::less_equal<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::greater:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::greater<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::greater_equal:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::greater_equal<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::bit_and: result.words[lane] = a & b; break;
            case ir::BinaryOp::bit_or: result.words[lane] = a | b; break;
            case ir::BinaryOp::bit_xor: result.words[lane] = a ^ b; break;
            case ir::BinaryOp::logical_and:
                result.words[lane] = (a != 0u && b != 0u) ? 1u : 0u;
                break;
            case ir::BinaryOp::logical_or:
                result.words[lane] = (a != 0u || b != 0u) ? 1u : 0u;
                break;
        }
      }
    }
    return result;
}

std::expected<Value, Error> evaluate(ir::NodeId id, LaneContext &context) {
    return context.expressions.evaluate(id, [&]() -> std::expected<Value, Error> {
        return evaluate_node(id, context);
    });
}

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
            if (node.intrinsic == ir::IntrinsicOp::atan2) {
                auto value = evaluate(node.operands[1], context);
                if (!value) { return std::unexpected(value.error()); }
                rhs = *value;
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
                    case ir::IntrinsicOp::isfinite:
                        result.words[lane] = std::isfinite(x) ? 1u : 0u; continue;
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
            auto index = checked_index(*index_value, buffer, node);
            if (!index) { return std::unexpected(index.error()); }
            Value result{.type = node.type};
            std::scoped_lock lock{buffer.mutex};
            std::memcpy(result.words.data(),
                        buffer.host_bytes().data() + *index * buffer.element_size,
                        std::min(buffer.element_size, sizeof(result.words)));
            return result;
        }
        case ir::NodeKind::uniform_read: {
            auto &uniform = *context.bindings->at(node.index).buffer;
            Value result{.type = node.type};
            std::scoped_lock lock{uniform.mutex};
            if (node.type.is_bool()) {
                // Host/MSL bools occupy bytes; interpreter components occupy words.
                for (std::size_t lane = 0; lane < node.type.lanes; ++lane) {
                    result.words[lane] = uniform.host_bytes()[lane] != std::byte{0} ? 1u : 0u;
                }
            } else {
                std::memcpy(result.words.data(), uniform.host_bytes().data(),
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
            std::scoped_lock lock{texture.mutex};
            std::memcpy(result.words.data(), texture.host_bytes().data() + offset, sizeof(float4));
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
            if (!std::isfinite(input_u) || !std::isfinite(input_v)) {
                return std::unexpected(node_error(
                    ErrorCode::execution_failed, "texture sample coordinates must be finite", node));
            }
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
                std::memcpy(value.words.data(), texture.host_bytes().data() + offset, sizeof(float4));
                return value;
            };
            std::scoped_lock lock{texture.mutex};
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
            auto index = checked_index(*index_value, buffer, node);
            if (!index) { return std::unexpected(index.error()); }
            Value previous{.type = node.type};
            std::scoped_lock lock{buffer.mutex};
            auto *address = buffer.host_bytes().data() + *index * buffer.element_size;
            std::memcpy(previous.words.data(), address, buffer.element_size);
            const auto next = previous.words[0] + increment->words[0];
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

enum class Signal : std::uint8_t { none, break_, continue_, return_ };

[[nodiscard]] std::expected<Signal, Error>
execute_block(ir::BlockId block_id, LaneContext &context,
              std::size_t begin = 0u,
              std::size_t end = std::numeric_limits<std::size_t>::max());

[[nodiscard]] std::expected<Signal, Error>
execute_statement(const ir::Statement &statement, LaneContext &context) {
    const auto &function = *context.function;
    switch (statement.kind) {
        case ir::StatementKind::declare_local: {
            Value value = zero(function.node(statement.operands[0]).type);
            if (statement.operands[1] != ir::invalid_node) {
                auto initial = evaluate(statement.operands[1], context);
                if (!initial) { return std::unexpected(initial.error()); }
                value = *initial;
            }
            context.locals[statement.operands[0]] = value;
            return Signal::none;
        }
        case ir::StatementKind::assign_local: {
            auto value = evaluate(statement.operands[1], context);
            if (!value) { return std::unexpected(value.error()); }
            context.locals[statement.operands[0]] = *value;
            return Signal::none;
        }
        case ir::StatementKind::buffer_write: {
            auto index_value = evaluate(statement.operands[0], context);
            if (!index_value) { return std::unexpected(index_value.error()); }
            auto value = evaluate(statement.operands[1], context);
            if (!value) { return std::unexpected(value.error()); }
            auto &buffer = *context.bindings->at(statement.index).buffer;
            ir::Node synthetic{.id = statement.operands[1], .location = statement.location};
            auto index = checked_index(*index_value, buffer, synthetic);
            if (!index) { return std::unexpected(index.error()); }
            std::scoped_lock lock{buffer.mutex};
            std::memcpy(buffer.host_bytes().data() + *index * buffer.element_size,
                        value->words.data(), buffer.element_size);
            return Signal::none;
        }
        case ir::StatementKind::texture_write: {
            auto coordinate = evaluate(statement.operands[0], context);
            if (!coordinate) { return std::unexpected(coordinate.error()); }
            auto value = evaluate(statement.operands[1], context);
            if (!value) { return std::unexpected(value.error()); }
            auto &texture = *context.bindings->at(statement.index).texture;
            const auto x = coordinate->words[0];
            const auto y = coordinate->words[1];
            if (x >= texture.width || y >= texture.height) {
                return std::unexpected(Error{.code = ErrorCode::out_of_bounds,
                                             .message = "texture write is out of bounds",
                                             .location = statement.location});
            }
            const auto offset = (static_cast<std::size_t>(y) * texture.width + x) * sizeof(float4);
            std::scoped_lock lock{texture.mutex};
            std::memcpy(texture.host_bytes().data() + offset, value->words.data(), sizeof(float4));
            return Signal::none;
        }
        case ir::StatementKind::private_write: {
            auto index_value = evaluate(statement.operands[0], context);
            if (!index_value) { return std::unexpected(index_value.error()); }
            auto value = evaluate(statement.operands[1], context);
            if (!value) { return std::unexpected(value.error()); }
            const auto index = static_cast<std::size_t>(as_u32(*index_value));
            auto &allocation = context.private_memory.at(statement.index);
            if (index >= allocation.size()) {
                return std::unexpected(Error{.code = ErrorCode::out_of_bounds,
                                             .message = "private array write is out of bounds",
                                             .location = statement.location});
            }
            allocation[index] = *value;
            return Signal::none;
        }
        case ir::StatementKind::shared_write: {
            auto index_value = evaluate(statement.operands[0], context);
            if (!index_value) { return std::unexpected(index_value.error()); }
            auto value = evaluate(statement.operands[1], context);
            if (!value) { return std::unexpected(value.error()); }
            const auto index = static_cast<std::size_t>(as_u32(*index_value));
            auto &allocation = context.shared->allocations.at(statement.index);
            if (index >= allocation.size()) {
                return std::unexpected(Error{.code = ErrorCode::out_of_bounds,
                                             .message = "threadgroup array write is out of bounds",
                                             .location = statement.location});
            }
            allocation[index] = *value;
            return Signal::none;
        }
        case ir::StatementKind::set_position:
        case ir::StatementKind::set_varying:
        case ir::StatementKind::set_color:
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "graphics statement cannot run in the compute interpreter",
                                         .location = statement.location});
        case ir::StatementKind::if_: {
            auto condition = evaluate(statement.operands[0], context);
            if (!condition) { return std::unexpected(condition.error()); }
            if (as_bool(*condition)) { return execute_block(statement.body, context); }
            if (statement.else_body != ir::invalid_block) {
                return execute_block(statement.else_body, context);
            }
            return Signal::none;
        }
        case ir::StatementKind::for_: {
            auto begin_value = evaluate(statement.operands[1], context);
            auto end_value = evaluate(statement.operands[2], context);
            auto step_value = evaluate(statement.operands[3], context);
            if (!begin_value) { return std::unexpected(begin_value.error()); }
            if (!end_value) { return std::unexpected(end_value.error()); }
            if (!step_value) { return std::unexpected(step_value.error()); }
            const auto step = as_u32(*step_value);
            if (step == 0u) {
                return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                             .message = "$for step must not be zero",
                                             .location = statement.location});
            }
            for (auto i = as_u32(*begin_value); i < as_u32(*end_value); i += step) {
                if (++context.loop_iterations > 1'000'000u) {
                    return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                 .message = "interpreter loop iteration limit exceeded",
                                                 .location = statement.location});
                }
                context.locals[statement.operands[0]] = Value{
                    .type = ir::type_of<std::uint32_t>(), .words = {i, 0u, 0u, 0u}};
                auto signal = execute_block(statement.body, context);
                if (!signal) { return std::unexpected(signal.error()); }
                if (*signal == Signal::break_) { break; }
                if (*signal == Signal::return_) { return Signal::return_; }
            }
            return Signal::none;
        }
        case ir::StatementKind::while_: {
            while (true) {
                auto condition = evaluate(statement.operands[0], context);
                if (!condition) { return std::unexpected(condition.error()); }
                if (!as_bool(*condition)) { break; }
                if (++context.loop_iterations > 1'000'000u) {
                    return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                 .message = "interpreter loop iteration limit exceeded",
                                                 .location = statement.location});
                }
                auto signal = execute_block(statement.body, context);
                if (!signal) { return std::unexpected(signal.error()); }
                if (*signal == Signal::break_) { break; }
                if (*signal == Signal::return_) { return Signal::return_; }
            }
            return Signal::none;
        }
        case ir::StatementKind::loop: {
            while (true) {
                if (++context.loop_iterations > 1'000'000u) {
                    return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                 .message = "interpreter loop iteration limit exceeded",
                                                 .location = statement.location});
                }
                auto signal = execute_block(statement.body, context);
                if (!signal) { return std::unexpected(signal.error()); }
                if (*signal == Signal::break_) { break; }
                if (*signal == Signal::return_) { return Signal::return_; }
            }
            return Signal::none;
        }
        case ir::StatementKind::break_: return Signal::break_;
        case ir::StatementKind::continue_: return Signal::continue_;
        case ir::StatementKind::return_: return Signal::return_;
        case ir::StatementKind::barrier: return Signal::none;
        case ir::StatementKind::expression: {
            context.effects[statement.operands[0]].reset();
            auto value = evaluate(statement.operands[0], context);
            if (!value) { return std::unexpected(value.error()); }
            return Signal::none;
        }
    }
    return Signal::none;
}

std::expected<Signal, Error> execute_block(ir::BlockId block_id,
                                           LaneContext &context,
                                           std::size_t begin,
                                           std::size_t end) {
    const auto &statements = context.function->block(block_id).statements;
    end = std::min(end, statements.size());
    for (auto i = begin; i < end; ++i) {
        auto signal = execute_statement(statements[i], context);
        if (!signal) { return std::unexpected(signal.error()); }
        if (*signal != Signal::none) { return signal; }
    }
    return Signal::none;
}

[[nodiscard]] std::expected<void, Error>
execute_group(const detail::DispatchCommand &command, DispatchSize group_id) {
    const auto &function = *command.pipeline->function;
    GroupMemory shared;
    for (const auto &allocation : function.shared_allocations) {
        shared.allocations.emplace_back(allocation.count, zero(allocation.element_type));
    }

    std::vector<LaneContext> lanes;
    const DispatchSize origin{
        group_id.x * command.threadgroup.x,
        group_id.y * command.threadgroup.y,
        group_id.z * command.threadgroup.z,
    };
    const DispatchSize active{
        std::min(command.threadgroup.x, command.dispatch.x - origin.x),
        std::min(command.threadgroup.y, command.dispatch.y - origin.y),
        std::min(command.threadgroup.z, command.dispatch.z - origin.z),
    };
    for (std::uint32_t z = 0; z < active.z; ++z) {
        for (std::uint32_t y = 0; y < active.y; ++y) {
            for (std::uint32_t x = 0; x < active.x; ++x) {
                const DispatchSize global{
                    origin.x + x,
                    origin.y + y,
                    origin.z + z,
                };
                std::vector<std::vector<Value>> private_memory;
                for (const auto &allocation : function.private_allocations) {
                    private_memory.emplace_back(
                        allocation.count, zero(allocation.element_type));
                }
                lanes.emplace_back(LaneContext{
                    .function = &function,
                    .bindings = &command.bindings,
                    .dispatch = command.dispatch,
                    .group_size = command.threadgroup,
                    .global_id = global,
                    .local_id = {x, y, z},
                    .group_id = group_id,
                    .shared = &shared,
                    .private_memory = std::move(private_memory),
                    .locals = std::vector<std::optional<Value>>(function.nodes.size()),
                    .effects = std::vector<std::optional<Value>>(function.nodes.size()),
                });
            }
        }
    }

    const auto &top = function.block(function.entry_block).statements;
    std::size_t segment_begin = 0u;
    for (std::size_t i = 0; i <= top.size(); ++i) {
        const bool barrier = i < top.size() && top[i].kind == ir::StatementKind::barrier;
        if (i != top.size() && !barrier) { continue; }
        for (auto &lane : lanes) {
            auto signal = execute_block(function.entry_block, lane, segment_begin, i);
            if (!signal) { return std::unexpected(signal.error()); }
        }
        segment_begin = i + 1u;
    }
    return {};
}

[[nodiscard]] std::expected<void, Error>
execute_dispatch(const detail::DispatchCommand &command) {
    if (command.pipeline->backend != detail::BackendKind::interpreter) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "pipeline belongs to a different backend"});
    }
    const DispatchSize groups{
        1u + (command.dispatch.x - 1u) / command.threadgroup.x,
        1u + (command.dispatch.y - 1u) / command.threadgroup.y,
        1u + (command.dispatch.z - 1u) / command.threadgroup.z,
    };
    for (std::uint32_t z = 0; z < groups.z; ++z) {
        for (std::uint32_t y = 0; y < groups.y; ++y) {
            for (std::uint32_t x = 0; x < groups.x; ++x) {
                if (auto result = execute_group(command, {x, y, z}); !result) { return result; }
            }
        }
    }
    return {};
}

class InterpreterPipeline final : public detail::PipelineImpl {};

class CpuBuffer final : public detail::BufferState {
    std::vector<std::byte> _bytes;
public:
    explicit CpuBuffer(std::size_t size) : _bytes(size) {}
    std::span<std::byte> host_bytes() noexcept override { return _bytes; }
};

class CpuTexture final : public detail::TextureState {
    std::vector<std::byte> _bytes;
public:
    explicit CpuTexture(std::size_t size) : _bytes(size) {}
    std::span<std::byte> host_bytes() noexcept override { return _bytes; }
};

std::expected<void, Error> execute_command(const detail::RecordedCommand &recorded) {
    return std::visit([](const auto &command) -> std::expected<void, Error> {
        using T = std::decay_t<decltype(command)>;
        if constexpr (std::same_as<T, detail::DispatchCommand>) {
            return execute_dispatch(command);
        } else if constexpr (std::same_as<T, detail::BufferCopyCommand>) {
            const auto size = command.count * command.source->element_size;
            if (size == 0) { return {}; }
            auto copy = [&] {
                std::memmove(command.target->host_bytes().data() + command.target_offset * command.target->element_size,
                             command.source->host_bytes().data() + command.source_offset * command.source->element_size, size);
            };
            if (command.source == command.target) {
                std::scoped_lock lock{command.source->mutex};
                copy();
            } else {
                std::scoped_lock lock{command.source->mutex, command.target->mutex};
                copy();
            }
        } else if constexpr (std::same_as<T, detail::BufferUploadCommand> ||
                             std::same_as<T, detail::TextureUploadCommand>) {
            std::size_t offset = 0;
            if constexpr (std::same_as<T, detail::BufferUploadCommand>) { offset = command.offset; }
            std::scoped_lock lock{command.target->mutex};
            if (!command.data.empty()) {
                std::memcpy(command.target->host_bytes().data() + offset,
                            command.data.data(), command.data.size());
            }
        } else if constexpr (std::same_as<T, detail::BufferDownloadCommand> ||
                             std::same_as<T, detail::TextureDownloadCommand>) {
            std::size_t offset = 0;
            if constexpr (std::same_as<T, detail::BufferDownloadCommand>) { offset = command.offset; }
            std::scoped_lock lock{command.source->mutex};
            if (!command.result->bytes.empty()) {
                std::memcpy(command.result->bytes.data(),
                            command.source->host_bytes().data() + offset, command.result->bytes.size());
            }
        } else {
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "Interpreter does not support native extension commands"});
        }
        return {};
    }, recorded);
}

// One worker per CPU stream, not one thread per submission. The worker owns only its queue state.
class InterpreterStream final : public detail::StreamImpl {
    struct Work {
        detail::CommandList list;
        std::shared_ptr<detail::Completion> completion;
    };
    struct Queue {
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<Work> work;
        bool stopping{false};
    };
    DeviceId _device;
    std::shared_ptr<Queue> _queue{std::make_shared<Queue>()};
    std::thread _worker;
public:
    explicit InterpreterStream(DeviceId device)
        : _device{device}, _worker{[queue = _queue] {
            for (;;) {
                Work work;
                {
                    std::unique_lock lock{queue->mutex};
                    queue->changed.wait(lock, [&] { return queue->stopping || !queue->work.empty(); });
                    if (queue->work.empty()) { return; }
                    work = std::move(queue->work.front());
                    queue->work.pop_front();
                }
                std::expected<void, Error> result;
                try {
                    for (const auto &wait : work.list.waits) {
                        result = wait->wait();
                        if (!result) { break; }
                    }
                    if (result) {
                        // A serial stream implements every resource dependency by command order.
                        for (const auto &command : work.list.commands) {
                            result = execute_command(command);
                            if (!result) { break; }
                        }
                    }
                } catch (const std::exception &error) {
                    result = std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
                }
                work.completion->finish(std::move(result));
            }
        }} {}

    ~InterpreterStream() override {
        {
            std::scoped_lock lock{_queue->mutex};
            _queue->stopping = true;
        }
        _queue->changed.notify_all();
        // The final resource reference may be released by this stream's own worker.
        if (_worker.get_id() == std::this_thread::get_id()) { _worker.detach(); }
        else { _worker.join(); }
    }

    std::expected<std::shared_ptr<detail::Completion>, Error> enqueue(detail::CommandList list) override {
        auto completion = std::make_shared<detail::Completion>();
        completion->device_id = _device;
        completion->dependencies = list.waits;
        {
            std::scoped_lock lock{_queue->mutex};
            _queue->work.push_back({std::move(list), completion});
        }
        _queue->changed.notify_one();
        return completion;
    }
};

class InterpreterDevice final : public detail::DeviceImpl {
public:
    detail::BackendKind kind() const noexcept override { return detail::BackendKind::interpreter; }
    std::string name() const override { return "Runes CPU interpreter"; }
    DeviceCapabilities capabilities() const noexcept override {
        // The interpreter materializes only active lanes in partial groups.
        constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
        return {.max_threadgroup_size_x = limit, .max_threadgroup_size_y = limit,
                .max_threadgroup_size_z = limit, .max_threads_per_threadgroup = limit};
    }

    std::shared_ptr<detail::BufferState> create_buffer(detail::BufferDesc desc) override {
        auto state = std::make_shared<CpuBuffer>(desc.element_size * desc.count);
        state->owner = shared_from_this();
        state->device_id = device_id();
        state->type = desc.type;
        state->element_size = desc.element_size;
        state->count = desc.count;
        return state;
    }
    std::shared_ptr<detail::TextureState> create_texture(detail::TextureDesc desc) override {
        auto size = static_cast<std::size_t>(desc.width) * desc.height *
                    (desc.format == detail::TextureFormat::rgba32float ? sizeof(float4) : sizeof(float));
        auto state = std::make_shared<CpuTexture>(size);
        state->owner = shared_from_this();
        state->device_id = device_id();
        state->type = ir::type_of<float4>();
        state->width = desc.width;
        state->height = desc.height;
        state->format = desc.format;
        return state;
    }
    std::shared_ptr<detail::SamplerState> create_sampler(
        detail::Filter filter, detail::AddressMode u, detail::AddressMode v) override {
        auto state = std::make_shared<detail::SamplerState>();
        state->owner = shared_from_this();
        state->device_id = device_id();
        state->filter = filter;
        state->address_u = u;
        state->address_v = v;
        return state;
    }
    std::expected<std::shared_ptr<detail::StreamImpl>, Error> create_stream() override {
        return std::make_shared<InterpreterStream>(device_id());
    }
    std::expected<std::shared_ptr<detail::PipelineImpl>, Error> compile(
        std::shared_ptr<const ir::Function> function, CompileOptions options) override {
        (void)options;
        if (auto result = ir::validate(*function); !result) { return std::unexpected(result.error()); }
        for (const auto &node : function->nodes) {
            if (node.kind == ir::NodeKind::trace_closest || node.kind == ir::NodeKind::trace_occluded) {
                return std::unexpected(node_error(ErrorCode::unsupported,
                    "hardware ray tracing is not supported by the interpreter", node));
            }
        }
        for (const auto &parameter : function->parameters) {
            if (parameter.kind == ir::ParameterKind::acceleration_structure) {
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                    .message = "acceleration structures are not supported by the interpreter"});
            }
        }
        auto pipeline = std::make_shared<InterpreterPipeline>();
        pipeline->owner = shared_from_this();
        pipeline->device_id = device_id();
        pipeline->backend = kind();
        pipeline->function = std::move(function);
        pipeline->generated_source = ir::dump(*pipeline->function);
        return pipeline;
    }
};

} // namespace

Device create_device() { return Device{std::make_shared<InterpreterDevice>()}; }

} // namespace runes::interpreter
