#include "backend_device.hpp"
#include <runes/codegen/msl.hpp>
#ifdef RUNES_TEST_VULKAN
#include <runes/codegen/spirv.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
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
}

void scalar_values(Device &device) {
    const std::array<float, 7> inputs{0.f, .125f, .5f, 1.f, 2.f, 4.f, 8.f};
    Kernel1D kernel = [](BufferRead<float> in, BufferWrite<float> out) {
        const auto i = dispatch_id().x;
        const auto x = in.read(i);
        const auto base = i * 8u;
        out.write(base + 0u, sqrt(x));
        out.write(base + 1u, sin(x));
        out.write(base + 2u, cos(x));
        out.write(base + 3u, floor(-x));
        out.write(base + 4u, atan2(x - 2.f, 1.f - x));
        out.write(base + 5u, acos(x / 4.f - 1.f));
        out.write(base + 6u, exp(x / 4.f));
        out.write(base + 7u, cast<float>(isfinite(x)));
    };
    auto input = require(device.create_buffer<float>(std::span{inputs}));
    auto output = device.create_buffer<float>(inputs.size() * 8);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<std::uint32_t>(inputs.size()), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto x = inputs[i];
        const std::array expected{std::sqrt(x), std::sin(x), std::cos(x), std::floor(-x),
            std::atan2(x - 2.f, 1.f - x), std::acos(x / 4.f - 1.f), std::exp(x / 4.f), 1.f};
        for (std::size_t k = 0; k < expected.size(); ++k) { near(values[i * 8 + k], expected[k], "scalar math"); }
    }
}

template<typename V>
void vector_math(Device &device, const std::array<V, 2> &inputs) {
    Kernel1D kernel = [](BufferRead<V> in, BufferWrite<V> out) {
        const auto i = dispatch_id().x;
        const auto x = in.read(i);
        const auto base = i * 7u;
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
    };
    auto input = require(device.create_buffer<V>(std::span{inputs}));
    auto output = device.create_buffer<V>(inputs.size() * 7);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), 2u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        for (std::size_t c = 0; c < ir::type_of<V>().lanes; ++c) {
            const auto x = inputs[i][c];
            const std::array expected{std::sqrt(x), std::sin(x), std::cos(x), std::floor(-x),
                std::atan2(x, c % 2 ? 1.f : -1.f), std::acos(x / 8.f), std::exp(x / 4.f)};
            for (std::size_t k = 0; k < expected.size(); ++k) { near(values[i * 7 + k][c], expected[k], "vector math"); }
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
        scalar_values(*device);
        vector_values(*device);
        snapshots(*device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
