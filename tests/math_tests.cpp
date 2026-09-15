#include "backend_device.hpp"
#include <runes/codegen/msl.hpp>
#ifdef RUNES_TEST_VULKAN
#include <runes/codegen/spirv.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <bit>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) { throw std::runtime_error{message}; }
}
template<typename T> T require(std::expected<T, Error> value) {
    if (!value) { throw std::runtime_error{value.error().describe()}; }
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) { throw std::runtime_error{value.error().describe()}; }
}
void near(float actual, float expected, const char *operation) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 2e-5f * std::max(1.f, std::abs(expected))) {
        throw std::runtime_error{std::string{operation} + ": actual=" + std::to_string(actual) +
                                 ", expected=" + std::to_string(expected)};
    }
}
template<typename T> concept HasSqrt = requires(T x) { runes::sqrt(x); };
static_assert(HasSqrt<Float> && HasSqrt<Float3> && !HasSqrt<UInt> && !HasSqrt<dsl::Var<float3x3>>);
static_assert(std::same_as<decltype(runes::isfinite(std::declval<Float>())), Bool>);
static_assert(std::same_as<decltype(runes::isfinite(std::declval<Float3>())), Bool3>);

template<typename L, typename R> concept HasMin = requires(L l, R r) { runes::min(l, r); };
template<typename L, typename R> concept HasDot = requires(L l, R r) { runes::dot(l, r); };
template<typename L, typename R> concept HasCross = requires(L l, R r) { runes::cross(l, r); };
template<typename L, typename R> concept HasScale = requires(L l, R r) { runes::scale(l, r); };
static_assert(HasMin<Float, float> && HasMin<float, Float> && HasMin<Float3, float3>);
static_assert(!HasMin<float, float> && !HasMin<Float3, Float2> && !HasMin<Float, UInt>);
static_assert(!HasMin<UInt, UInt> && !HasMin<dsl::Var<float3x3>, dsl::Var<float3x3>>);
static_assert(HasDot<Float2, Float2> && HasDot<Float3, Float3> && HasDot<Float4, Float4>);
static_assert(!HasDot<Float, Float> && !HasDot<Float2, Float3>);
static_assert(HasCross<Float3, float3> && !HasCross<Float2, Float2> && !HasCross<Float4, Float4>);
static_assert(HasScale<Float3, float> && HasScale<Float3, Float> && !HasScale<Float3, UInt>);

void ordered_values(Device &device) {
    const auto nan = std::bit_cast<float>(0xffc01234u);
    const auto inf = std::numeric_limits<float>::infinity();
    const std::array<float2, 9> inputs{float2{nan, 2.f}, float2{2.f, nan}, float2{-0.f, 0.f},
        float2{0.f, -0.f}, float2{inf, -inf}, float2{-inf, inf}, float2{-3.f, 2.f},
        float2{std::numeric_limits<float>::min(), -std::numeric_limits<float>::min()}, float2{1.f, 1.f}};
    Kernel1D kernel = [](BufferRead<float2> input, BufferWrite<uint4> output) {
        const auto i = dispatch_id().x;
        auto pair = input.read(i);
        Float a = extract<0>(pair), b = extract<1>(pair);
        auto lo = runes::min(a, b), hi = runes::max(a, b);
        auto positive = runes::abs(a), limited = runes::clamp(a, -1.f, 1.f);
        a = 42.f; b = 43.f; // All four results must already be snapshots.
        output.write(i, bitcast<uint4>(make_float4(lo, hi, positive, limited)));
    };
    auto input = require(device.create_buffer<float2>(std::span{inputs}));
    auto output = device.create_buffer<uint4>(inputs.size());
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(inputs.size()), 1));
    require(require(device.submit(std::move(commands))).wait());
    auto values = require(output.download());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const float a = inputs[i][0], b = inputs[i][1];
        const float low = a < -1.f ? -1.f : a;
        const std::array expected{std::bit_cast<std::uint32_t>(b < a ? b : a),
            std::bit_cast<std::uint32_t>(b > a ? b : a), std::bit_cast<std::uint32_t>(a) & 0x7fffffffu,
            std::bit_cast<std::uint32_t>(1.f < low ? 1.f : low)};
        for (unsigned k = 0; k < 4; ++k)
            if (values[i][k] != expected[k])
                throw std::runtime_error("ordered math input=" + std::to_string(i) + " operation=" +
                    std::to_string(k) + " actual bits=" + std::to_string(values[i][k]) +
                    " expected bits=" + std::to_string(expected[k]));
    }
}

template<typename V>
void composed_vectors(Device &device) {
    constexpr auto n = ir::type_of<V>().lanes;
    V a{}, b{}, low{}, high{};
    for (unsigned c = 0; c < n; ++c) { a[c] = float(c) - 2.f; b[c] = 1.f - float(c); low[c] = -1.f; high[c] = 1.f; }
    const std::array<V, 2> inputs{a, b};
    Kernel1D kernel = [low, high](BufferRead<V> input, BufferWrite<V> output, BufferWrite<float> scalar) {
        auto a = input.read(0u), b = input.read(1u);
        output.write(0u, runes::min(a, b)); output.write(1u, runes::max(a, b));
        output.write(2u, runes::abs(a)); output.write(3u, runes::clamp(a, low, high));
        output.write(4u, runes::scale(a, 2.f)); output.write(5u, runes::splat<n>(def(-0.f)));
        scalar.write(0u, runes::dot(a, b));
        if constexpr (n == 3) output.write(6u, runes::cross(a, b));
    };
    auto input = require(device.create_buffer<V>(std::span{inputs}));
    auto output = device.create_buffer<V>(n == 3 ? 7 : 6);
    auto scalar = device.create_buffer<float>(1);
    auto pipeline = require(device.compile(kernel)); CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output, scalar), 1, 1));
    require(require(device.submit(std::move(commands))).wait());
    auto values = require(output.download());
    float sum = a[0] * b[0];
    for (unsigned c = 0; c < n; ++c) {
        const std::array expected{std::min(a[c], b[c]), std::max(a[c], b[c]), std::abs(a[c]),
            std::clamp(a[c], -1.f, 1.f), a[c] * 2.f, -0.f};
        for (unsigned k = 0; k < 6; ++k)
            if (std::bit_cast<std::uint32_t>(values[k][c]) != std::bit_cast<std::uint32_t>(expected[k]))
                throw std::runtime_error("vector math lanes=" + std::to_string(n) + " component=" +
                    std::to_string(c) + " operation=" + std::to_string(k) + " actual bits=" +
                    std::to_string(std::bit_cast<std::uint32_t>(values[k][c])) + " expected bits=" +
                    std::to_string(std::bit_cast<std::uint32_t>(expected[k])));
        if (c) sum += a[c] * b[c];
    }
    check(require(scalar.download())[0] == sum, "dot value differs");
    if constexpr (n == 3) {
        const V expected{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
        check(values[6] == expected, "cross value differs");
    }
}

void composed_contracts(Device &device) {
    std::optional<Expr<float3>> escaped;
    Kernel1D first = [&] { escaped.emplace(Float3{float3{1.f, 2.f, 3.f}}); };
    for (unsigned operation = 0; operation != 7; ++operation) {
        Kernel1D bad = [&] {
            Float3 current{float3{}};
            switch (operation) {
                case 0: (void)runes::min(current, *escaped); break;
                case 1: (void)runes::max(*escaped, current); break;
                case 2: (void)runes::abs(*escaped); break;
                case 3: (void)runes::clamp(current, *escaped, current); break;
                case 4: (void)runes::scale(*escaped, 2.f); break;
                case 5: (void)runes::dot(current, *escaped); break;
                case 6: (void)runes::cross(*escaped, current); break;
            }
        };
        check(bad.build_error().has_value(), "composed math accepted a foreign recording context");
    }
    Kernel1D order = [](BufferRead<float3> input, BufferWrite<float> out) {
        out.write(0u, runes::dot(input.read(0u), float3{1.f, 1.f, 1.f}));
        out.write(1u, runes::dot(input.read(1u), input.read(1u)));
    };
    const std::array inputs{float3{16777216.f, -16777216.f, 1.f}, float3{0.f, 0.f, 0.f}};
    auto input = require(device.create_buffer<float3>(std::span{inputs}));
    auto out = device.create_buffer<float>(2); auto pipeline = require(device.compile(order));
    CommandEncoder commands; require(commands.dispatch(pipeline(input, out), 1, 1));
    require(require(device.submit(std::move(commands))).wait());
    check(require(out.download()) == std::vector<float>{1.f, 0.f}, "dot changed reduction order or zero-vector result");
}

template<typename X, typename Y> concept HasPow = requires(X x, Y y) { runes::pow(x, y); };
template<typename X> concept HasLog2 = requires(X x) { runes::log2(x); runes::exp2(x); };
static_assert(HasPow<Float, float> && HasPow<float, Float> && HasPow<Float3, float3>);
static_assert(!HasPow<Float, UInt> && !HasPow<Float3, Float2> && !HasPow<float, float>);
static_assert(HasLog2<Float> && HasLog2<Float4> && !HasLog2<UInt> && !HasLog2<dsl::Var<float3x3>>);

void contracts() {
    Kernel1D kernel = [](BufferWrite<float> out) { out.write(0u, sqrt(def(4.f))); };
    check(!kernel.build_error(), "math recording failed");
    const auto &function = kernel.ir_function();
    const auto found = std::find_if(function.nodes.begin(), function.nodes.end(),
        [](const auto &n) { return n.kind == ir::NodeKind::intrinsic; });
    check(found != function.nodes.end(), "math was not recorded as an intrinsic");
    const auto id = found->id;
    check(!found->location.file.empty(), "math diagnostic has no source location");
    check(ir::dump(function).find("[op=sqrt]") != std::string::npos, "math dump omits operation");
    auto different = function;
    different.node(id).intrinsic = ir::IntrinsicOp::sin;
    require(ir::validate(different));
    check(ir::stable_hash(function) != ir::stable_hash(different), "math operation is missing from hash");
    for (const auto operation : {ir::IntrinsicOp::pow, ir::IntrinsicOp::exp2, ir::IntrinsicOp::log2}) {
        auto candidate = function;
        candidate.node(id).intrinsic = operation;
        if (operation == ir::IntrinsicOp::pow) candidate.node(id).operands[1] = found->operands[0];
        require(ir::validate(candidate));
        require(codegen::compile_msl(candidate));
#ifdef RUNES_TEST_VULKAN
        require(codegen::compile_spirv(candidate));
#endif
        check(ir::stable_hash(candidate) != ir::stable_hash(function), "color intrinsic missing from hash");
        if (operation == ir::IntrinsicOp::pow) candidate.node(id).operands[1] = ir::invalid_node;
        else candidate.node(id).operands[1] = found->operands[0];
        check(!ir::validate(candidate), "color intrinsic accepted incorrect arity");
    }
    auto invalid = function;
    invalid.node(id).intrinsic = static_cast<ir::IntrinsicOp>(255);
    check(!ir::validate(invalid), "unknown intrinsic accepted");
    invalid = function;
    invalid.node(id).intrinsic = ir::IntrinsicOp::atan2;
    check(!ir::validate(invalid), "atan2 accepted a missing operand");
    invalid = function;
    invalid.node(id).operands[1] = found->operands[0];
    check(!ir::validate(invalid), "unary math accepted an extra operand");
    invalid = function;
    invalid.node(id).type = ir::type_of<std::uint32_t>();
    check(!ir::validate(invalid), "math accepted an integer result");
    invalid = function;
    invalid.node(id).operands[0] = id;
    check(!ir::validate(invalid), "math expression cycle accepted");
    invalid = function;
    auto &statements = invalid.block(invalid.entry_block).statements;
    std::swap(statements[0], statements[1]);
    check(!ir::validate(invalid), "math accepted a source local before its declaration");
    const auto msl = require(codegen::compile_msl(function));
    check(msl.source.find("sqrt(") != std::string::npos, "MSL math lowering missing");
#ifdef RUNES_TEST_VULKAN
    auto spirv = require(codegen::compile_spirv(function));
    check(spirv.assembly.find("GLSL.std.450") != std::string::npos, "SPIR-V math import missing");
#endif
    std::optional<Expr<float>> escaped;
    Kernel1D first = [&] { escaped.emplace(sqrt(def(4.f))); };
    Kernel1D second = [&] { (void)cos(*escaped); };
    check(!first.build_error() && second.build_error(), "math allowed a cross-recording operand");
    Kernel1D binary_bad = [&] { (void)pow(def(2.f), *escaped); };
    check(binary_bad.build_error().has_value(), "pow allowed a cross-recording second operand");
}

void scalar_values(Device &device) {
    const std::array<float, 7> inputs{0.f, .125f, .5f, 1.f, 2.f, 4.f, 8.f};
    Kernel1D kernel = [](BufferRead<float> in, BufferWrite<float> out) {
        const auto i = dispatch_id().x;
        const auto x = in.read(i);
        const auto base = i * 11u;
        out.write(base + 0u, sqrt(x));
        out.write(base + 1u, sin(x));
        out.write(base + 2u, cos(x));
        out.write(base + 3u, floor(-x));
        out.write(base + 4u, atan2(x - 2.f, 1.f - x));
        out.write(base + 5u, acos(x / 4.f - 1.f));
        out.write(base + 6u, exp(x / 4.f));
        out.write(base + 7u, cast<float>(isfinite(x)));
        out.write(base + 8u, exp2(x / 4.f));
        out.write(base + 9u, log2(x + 1.f));
        out.write(base + 10u, pow(x, 1.f / 2.4f));
    };
    auto input = require(device.create_buffer<float>(std::span{inputs}));
    auto output = device.create_buffer<float>(inputs.size() * 11);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<std::uint32_t>(inputs.size()), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto x = inputs[i];
        const std::array expected{std::sqrt(x), std::sin(x), std::cos(x), std::floor(-x),
            std::atan2(x - 2.f, 1.f - x), std::acos(x / 4.f - 1.f), std::exp(x / 4.f), 1.f, std::exp2(x / 4.f), std::log2(x + 1.f), std::pow(x, 1.f / 2.4f)};
        for (std::size_t k = 0; k < expected.size(); ++k) { near(values[i * 11 + k], expected[k], "scalar math"); }
    }
}

template<typename V>
void vector_math(Device &device, const std::array<V, 2> &inputs) {
    Kernel1D kernel = [](BufferRead<V> in, BufferWrite<V> out) {
        const auto i = dispatch_id().x;
        const auto x = in.read(i);
        const auto base = i * 10u;
        out.write(base, sqrt(x));
        out.write(base + 1u, sin(x));
        out.write(base + 2u, cos(x));
        out.write(base + 3u, floor(-x));
        V signs{}, divisor{}, scale{};
        for (std::size_t c = 0; c < ir::type_of<V>().lanes; ++c) {
            signs[c] = c % 2 ? 1.f : -1.f;
            divisor[c] = 8.f;
            scale[c] = 4.f;
        }
        out.write(base + 4u, atan2(x, signs));
        out.write(base + 5u, acos(x / divisor));
        out.write(base + 6u, exp(x / scale));
        out.write(base + 7u, exp2(x / scale));
        out.write(base + 8u, log2(x));
        out.write(base + 9u, pow(x, signs));
    };
    auto input = require(device.create_buffer<V>(std::span{inputs}));
    auto output = device.create_buffer<V>(inputs.size() * 10);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), 2u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        for (std::size_t c = 0; c < ir::type_of<V>().lanes; ++c) {
            const auto x = inputs[i][c];
            const std::array expected{std::sqrt(x), std::sin(x), std::cos(x), std::floor(-x),
                std::atan2(x, c % 2 ? 1.f : -1.f), std::acos(x / 8.f), std::exp(x / 4.f), std::exp2(x / 4.f), std::log2(x), std::pow(x, c % 2 ? 1.f : -1.f)};
            for (std::size_t k = 0; k < expected.size(); ++k) { near(values[i * 10 + k][c], expected[k], "vector math"); }
        }
    }
}

void vector_values(Device &device) {
    vector_math<float2>(device, {float2{.125f, .5f}, float2{4.f, 8.f}});
    vector_math<float3>(device, {float3{.125f, .5f, 1.f}, float3{3.f, 6.f, 8.f}});
    vector_math<float4>(device, {float4{.125f, .5f, 1.f, 2.f}, float4{3.f, 4.f, 6.f, 8.f}});
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float3, 2> special{float3{inf, -inf, nan}, float3{-0.f, 1.f, std::numeric_limits<float>::max()}};
    Kernel1D classify = [](BufferRead<float3> in, BufferWrite<uint3> out) {
        const auto i = dispatch_id().x;
        out.write(i, cast<uint3>(isfinite(in.read(i))));
    };
    auto special_input = require(device.create_buffer<float3>(std::span{special}));
    auto flags = device.create_buffer<uint3>(special.size());
    auto classifier = require(device.compile(classify));
    CommandEncoder classify_commands;
    require(classify_commands.dispatch(classifier(special_input, flags), 2u, 1u));
    require(require(device.submit(std::move(classify_commands))).wait());
    const auto result = require(flags.download());
    check(result[0] == uint3{0u, 0u, 0u} && result[1] == uint3{1u, 1u, 1u}, "isfinite misclassified f32 values");
}

void snapshots(Device &device) {
    Callable<float(float)> length = [](Float x) { return sqrt(x * x + 1.f); };
    Kernel1D kernel = [length](BufferReadWrite<float> values, BufferWrite<float> out) {
        Float x = values.read(0u);
        const auto saved = sqrt(x);
        const auto called = length(x);
        x = 9.f;
        values.write(0u, 16.f);
        out.write(0u, saved);
        out.write(1u, called);
        for_(3u, [&](UInt i) {
            x = cast<float>(i + 1u);
            out.write(i + 2u, sqrt(x * x));
        });
        if_(x > 0.f, [&] { out.write(5u, length(x)); });
    };
    const std::array initial{4.f};
    auto input = require(device.create_buffer<float>(std::span{initial}));
    auto output = device.create_buffer<float>(6);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), 1u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const std::array expected{2.f, std::sqrt(17.f), 1.f, 2.f, 3.f, std::sqrt(10.f)};
    for (std::size_t k = 0; k < expected.size(); ++k) { near(values[k], expected[k], "math snapshot/callable/loop"); }
}
} // namespace

int main(int argc, char **argv) {
    try {
        contracts();
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        ordered_values(*device);
        composed_vectors<float2>(*device);
        composed_vectors<float3>(*device);
        composed_vectors<float4>(*device);
        composed_contracts(*device);
        scalar_values(*device);
        vector_values(*device);
        snapshots(*device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
