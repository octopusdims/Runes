#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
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
#include <vector>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error{message};
    }
}
template <typename T> T require(std::expected<T, Error> value) {
    if (!value) {
        throw std::runtime_error{value.error().describe()};
    }
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) {
        throw std::runtime_error{value.error().describe()};
    }
}
void expression_arguments(Device &device) {
    Callable<float(float, float3)> scale = [](Float factor, Float3 n) -> Float {
        return factor * dot(n, n);
    };
    auto make = [&](std::string label) {
        return Kernel1D{[&](BufferWrite<float4> out) {
            Var n = float3{3.f, 4.f, 0.f};
            const Float3 before = n;
            record_region(label, [&] {
                n.z = -n.y;
                out.write(dispatch_id().x, make_float4(scale(2.f, before), scale(n.x, n),
                    normalize_safe(Float3{0.f}, 1e-30f).x, max(0.f, n.y - 1.f)));
            });
        }};
    };
    auto kernel = make("math");
    const auto &regions = kernel.recording().diagnostics.regions;
    check(regions.size() == 1 && regions.front().nodes && regions.front().name == "math",
          "recording region missing");
    check(ir::stable_hash(tests::executable(kernel)) == ir::stable_hash(tests::executable(make("renamed"))),
          "profiling label changed kernel identity");
    auto output = device.create_buffer<float4>(1);
    CompilationDiagnostics diagnostics;
    auto shader = require(device.compile(kernel, {.diagnostics = &diagnostics}));
    check(diagnostics.preparation.recording_regions.size() == 1, "missing recording region in compiler report");
    CommandEncoder commands;
    require(commands.dispatch(shader(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()).at(0) == float4{50.f, 123.f, 0.f, 3.f}, "incorrect typed snapshot");
}
void near(float actual, float expected, const char *operation) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 2e-5f * std::max(1.f, std::abs(expected))) {
        throw std::runtime_error{std::string{operation} + ": actual=" + std::to_string(actual) +
                                 ", expected=" + std::to_string(expected)};
    }
}
template <typename T>
concept HasSqrt = requires(T x) { runes::sqrt(x); };
static_assert(HasSqrt<Float> && HasSqrt<Float3> && !HasSqrt<UInt> && !HasSqrt<dsl::Value<float3x3>>);
static_assert(std::same_as<decltype(runes::isfinite(std::declval<Float>())), Bool>);
static_assert(std::same_as<decltype(runes::isfinite(std::declval<Float3>())), Bool3>);

template <typename L, typename R>
concept HasMin = requires(L l, R r) { runes::min(l, r); };
template <typename L, typename R>
concept HasDot = requires(L l, R r) { runes::dot(l, r); };
template <typename L, typename R>
concept HasCross = requires(L l, R r) { runes::cross(l, r); };
template <typename L, typename R>
concept HasScale = requires(L l, R r) { runes::scale(l, r); };
static_assert(HasMin<Float, float> && HasMin<float, Float> && HasMin<Float3, float3>);
static_assert(HasMin<float, float> && !HasMin<Float3, Float2> && !HasMin<Float, UInt>);
static_assert(!HasMin<UInt, UInt> && !HasMin<dsl::Value<float3x3>, dsl::Value<float3x3>>);
static_assert(HasDot<Float2, Float2> && HasDot<Float3, Float3> && HasDot<Float4, Float4>);
static_assert(!HasDot<Float, Float> && !HasDot<Float2, Float3>);
static_assert(HasCross<Float3, float3> && !HasCross<Float2, Float2> && !HasCross<Float4, Float4>);
static_assert(HasScale<Float3, float> && HasScale<Float3, Float> && !HasScale<Float3, UInt>);

template <typename L, typename R>
concept CanAdd = requires(L l, R r) { l + r; };
template <typename L, typename R>
concept CanMultiplyAssign = requires(L l, R r) { l *= r; };
template <typename... T>
concept CanReduce = requires(T &...x) { all(x...); any(x...); none(x...); };
template <typename Y, typename N>
concept CanSelect = requires(Bool b, Y &yes, N &no) { runes::select(b, yes, no); };
static_assert(CanAdd<Float3, float> && CanAdd<Var<float>, Float4> && CanAdd<UInt, uint2>);
static_assert(!CanAdd<Float3, int> && !CanAdd<Float3, UInt> && !CanAdd<Float3, Float2>);
static_assert(CanMultiplyAssign<Var<uint3>, unsigned> && CanMultiplyAssign<Var<float3>, Float>);
static_assert(!CanMultiplyAssign<Var<uint3>, int> && !CanMultiplyAssign<Var<float>, Float3>);
static_assert(HasMin<Float3, float> && HasMin<Float, Float3> && !HasMin<Float3, unsigned>);
static_assert(!HasDot<Float3, Float> && !HasCross<Float, Float3>);
static_assert(CanReduce<Bool, Var<bool>> && CanReduce<Bool4> && CanReduce<Var<bool2>>);
static_assert(!CanReduce<> && !CanReduce<Float> && !CanReduce<Bool, UInt> && !CanReduce<bool>);
static_assert(CanSelect<Var<float3>, Float3> && CanSelect<unsigned, UInt>);
static_assert(!CanSelect<float, UInt> && !CanSelect<Float2, Float3> && !CanSelect<Float3, float>);

void mixed_operands(Device &device) {
    Kernel1D kernel = [](BufferWrite<float3> values, BufferWrite<uint4> masks) {
        const auto i = dispatch_id().x;
        Var factor = 2.f;
        Var v = dsl::make_float3(1.f, 2.f, 4.f);
        const auto filled = Float3{factor};
        v *= factor;
        v += 1.f;
        v -= factor;
        v /= 2.f;
        factor = 8.f;
        values.write(i * 4u, v);
        values.write(1u + i * 4u, factor / filled - v);
        values.write(2u + i * 4u, clamp(4.f - v, 1.f, 3.f));
        values.write(3u + i * 4u, max(2.f, min(v, factor)));

        const Bool a = (i & 1u) != 0u;
        Var b = (i & 2u) != 0u;
        Var flags = bool3{};
        flags.x = a;
        flags.y = b;
        flags.z = (i & 4u) != 0u;
        const auto c = flags.z;
        const auto bits = make_uint4(select(all(a, b, c), 1u, 0u), select(any(a, b, c), 1u, 0u),
                                    select(none(a, b, c), 1u, 0u), select(all(flags), 1u, 0u));
        Var fallback = UInt4{5u};
        Var result = bits + select(any(flags), UInt4{0u}, fallback);
        result += select(none(flags), 10u, 0u);
        fallback = UInt4{0u};
        flags = bool3{};
        masks.write(i, result);
    };
    auto values = device.create_buffer<float3>(32);
    auto masks = device.create_buffer<uint4>(8);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(values, masks), 8u));
    require(require(device.submit(std::move(commands))).wait());
    const auto out = require(values.download());
    const auto bits = require(masks.download());
    for (unsigned i = 0; i < 8; ++i) {
        check(out[i * 4] == float3{.5f, 1.5f, 3.5f}, "vector compound assignment");
        check(out[i * 4 + 1] == float3{3.5f, 2.5f, .5f}, "scalar left division or fill snapshot");
        check(out[i * 4 + 2] == float3{3.f, 2.5f, 1.f}, "vector clamp with scalar bounds");
        check(out[i * 4 + 3] == float3{2.f, 2.f, 3.5f}, "mixed min/max");
        const auto expected = i == 0 ? uint4{15u, 15u, 16u, 15u} : uint4{i == 7u, 1u, 0u, i == 7u};
        check(bits[i] == expected, "predicate reduction or value selection");
    }
}

void ordered_values(Device &device, bool fast_math = false) {
    const auto nan = std::bit_cast<float>(0xffc01234u);
    const auto inf = std::numeric_limits<float>::infinity();
    std::vector<float2> inputs{
        float2{nan, 2.f},
        float2{2.f, nan},
        float2{-0.f, 0.f},
        float2{0.f, -0.f},
        float2{inf, -inf},
        float2{-inf, inf},
        float2{-3.f, 2.f},
        float2{std::numeric_limits<float>::min(), -std::numeric_limits<float>::min()},
        float2{1.f, 1.f},
        float2{std::numeric_limits<float>::denorm_min(), 0.f},
        float2{0.f, -std::numeric_limits<float>::denorm_min()},
        float2{std::bit_cast<float>(0x00012345u), std::bit_cast<float>(0x00001234u)},
        float2{-3.f, -2.f},
        float2{-2.f, -3.f},
        float2{-inf, -1.f},
        float2{-1.f, -inf},
        float2{-0.f, -std::numeric_limits<float>::denorm_min()},
        float2{-0.f, -1.f},
        float2{-1.f, -0.f},
        float2{0.f, 1.f},
        float2{1.f, -0.f},
        float2{-std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::denorm_min()},
        float2{std::bit_cast<float>(0x007fffffu), std::bit_cast<float>(0x807fffffu)},
        float2{std::bit_cast<float>(0x807fffffu), std::bit_cast<float>(0x007fffffu)},
        float2{std::bit_cast<float>(0x80012345u), std::bit_cast<float>(0x80001234u)}};
    // Independent float comparisons exercise both signs, all exponent bands,
    // and NaN payloads against the backend's integer selection implementation.
    std::uint32_t state = 0x2917a5b3u;
    const auto random_bits = [&] {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    for (unsigned i = 0; i < 4096; ++i)
        inputs.push_back({std::bit_cast<float>(random_bits()), std::bit_cast<float>(random_bits())});
    Kernel1D kernel = [](BufferRead<float2> input, BufferWrite<uint4> output) {
        const auto i = dispatch_id().x;
        auto pair = input.read(i);
        Var<float> a = extract<0>(pair), b = extract<1>(pair);
        auto lo = runes::min(a.load(), b.load()), hi = runes::max(a.load(), b.load());
        auto positive = runes::abs(a.load()), limited = runes::clamp(a.load(), -1.f, 1.f);
        auto bounded = make_float4(runes::min(a.load(), 0.f), runes::max(a.load(), 0.f), runes::min(0.f, a.load()),
                                   runes::max(-0.f, a.load()));
        auto signed_bound = make_float4(runes::min(a.load(), -0.f), runes::max(a.load(), -0.f),
                                        runes::min(-0.f, a.load()), runes::max(0.f, a.load()));
        const auto mixed_bound = float2{std::numeric_limits<float>::denorm_min(), 2.f};
        const auto vector_low = runes::min(pair, mixed_bound), vector_high = runes::max(pair, mixed_bound);
        a.store(42.f);
        b.store(43.f); // All four results must already be snapshots.
        output.write(i, bitcast<uint4>(make_float4(lo, hi, positive, limited)));
        output.write(i + input.size(), bitcast<uint4>(bounded));
        output.write(i + input.size() * 2u,
                     bitcast<uint4>(make_float4(extract<0>(vector_low), extract<1>(vector_low), extract<0>(vector_high),
                                                extract<1>(vector_high))));
        output.write(i + input.size() * 3u, bitcast<uint4>(signed_bound));
    };
    auto input = require(device.create_buffer<float2>(std::span{inputs}));
    auto output = device.create_buffer<uint4>(inputs.size() * 4);
    auto pipeline = require(device.compile(kernel, {.fast_math = fast_math}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(inputs.size())));
    require(require(device.submit(std::move(commands))).wait());
    auto values = require(output.download());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto a = std::bit_cast<std::uint32_t>(inputs[i][0]);
        const auto b = std::bit_cast<std::uint32_t>(inputs[i][1]);
        // Keep the reference independent of host FP selection optimizations:
        // AppleClang can turn x < 0 ? x : +0 into a minimum that returns -0.
        const auto less = [](std::uint32_t x, std::uint32_t y) {
            const auto xm = x & 0x7fffffffu, ym = y & 0x7fffffffu;
            if (xm > 0x7f800000u || ym > 0x7f800000u || (xm | ym) == 0u) return false;
            const auto key = [](std::uint32_t bits) { return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u; };
            return key(x) < key(y);
        };
        const auto low = less(a, 0xbf800000u) ? 0xbf800000u : a;
        const std::array expected{less(b, a) ? b : a, less(a, b) ? b : a, a & 0x7fffffffu,
                                  less(0x3f800000u, low) ? 0x3f800000u : low};
        for (unsigned k = 0; k < 4; ++k)
            if (values[i][k] != expected[k])
                throw std::runtime_error("ordered math input=" + std::to_string(i) + " operation=" + std::to_string(k) +
                                         " actual bits=" + std::to_string(values[i][k]) +
                                         " expected bits=" + std::to_string(expected[k]));
        const std::array bounded{less(0u, a) ? 0u : a, less(a, 0u) ? 0u : a, less(a, 0u) ? a : 0u,
                                 less(0x80000000u, a) ? a : 0x80000000u};
        for (unsigned k = 0; k < 4; ++k)
            check(values[i + inputs.size()][k] == bounded[k], "constant-bound ordered math changed operand bits");
        const std::array signed_bound{less(0x80000000u, a) ? 0x80000000u : a, less(a, 0x80000000u) ? 0x80000000u : a,
                                      less(a, 0x80000000u) ? a : 0x80000000u, less(0u, a) ? a : 0u};
        for (unsigned k = 0; k < 4; ++k)
            check(values[i + inputs.size() * 3][k] == signed_bound[k],
                  "signed-zero bound ordered math changed operand bits");
        const std::array vector_expected{less(1u, a) ? 1u : a, less(0x40000000u, b) ? 0x40000000u : b,
                                         less(a, 1u) ? 1u : a, less(b, 0x40000000u) ? 0x40000000u : b};
        for (unsigned k = 0; k < 4; ++k)
            if (values[i + inputs.size() * 2][k] != vector_expected[k])
                throw std::runtime_error("mixed ordered math input=" + std::to_string(i) +
                                         " operation=" + std::to_string(k) +
                                         " actual bits=" + std::to_string(values[i + inputs.size() * 2][k]) +
                                         " expected bits=" + std::to_string(vector_expected[k]));
    }
}

template <typename V> void composed_vectors(Device &device) {
    static constexpr auto n = runes::type_of<V>().lanes;
    V a{}, b{}, low{}, high{};
    for (unsigned c = 0; c < n; ++c) {
        a[c] = float(c) - 2.f;
        b[c] = 1.f - float(c);
        low[c] = -1.f;
        high[c] = 1.f;
    }
    const std::array<V, 2> inputs{a, b};
    Kernel1D kernel = [low, high](BufferRead<V> input, BufferWrite<V> output, BufferWrite<float> scalar) {
        auto a = input.read(0u), b = input.read(1u);
        output.write(0u, runes::min(a, b));
        output.write(1u, runes::max(a, b));
        output.write(2u, runes::abs(a));
        output.write(3u, runes::clamp(a, low, high));
        output.write(4u, runes::scale(a, 2.f));
        output.write(5u, runes::splat<n>(def(-0.f)));
        scalar.write(0u, runes::dot(a, b));
        if constexpr (n == 3) output.write(6u, runes::cross(a, b));
    };
    auto input = require(device.create_buffer<V>(std::span{inputs}));
    auto output = device.create_buffer<V>(n == 3 ? 7 : 6);
    auto scalar = device.create_buffer<float>(1);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output, scalar), 1));
    require(require(device.submit(std::move(commands))).wait());
    auto values = require(output.download());
    float sum = a[0] * b[0];
    for (unsigned c = 0; c < n; ++c) {
        const std::array expected{std::min(a[c], b[c]),        std::max(a[c], b[c]), std::abs(a[c]),
                                  std::clamp(a[c], -1.f, 1.f), a[c] * 2.f,           -0.f};
        for (unsigned k = 0; k < 6; ++k)
            if (std::bit_cast<std::uint32_t>(values[k][c]) != std::bit_cast<std::uint32_t>(expected[k]))
                throw std::runtime_error("vector math lanes=" + std::to_string(n) + " component=" + std::to_string(c) +
                                         " operation=" + std::to_string(k) +
                                         " actual bits=" + std::to_string(std::bit_cast<std::uint32_t>(values[k][c])) +
                                         " expected bits=" + std::to_string(std::bit_cast<std::uint32_t>(expected[k])));
        if (c) sum += a[c] * b[c];
    }
    check(require(scalar.download())[0] == sum, "dot value differs");
    if constexpr (n == 3) {
        const V expected{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
        check(values[6] == expected, "cross value differs");
    }
}

void composed_contracts(Device &device) {
    std::optional<Value<float3>> escaped;
    Kernel1D first = [&] { escaped.emplace(Float3{float3{1.f, 2.f, 3.f}}); };
    for (unsigned operation = 0; operation != 7; ++operation) {
        Kernel1D bad = [&] {
            Float3 current{float3{}};
            switch (operation) {
            case 0:
                (void)runes::min(current, *escaped);
                break;
            case 1:
                (void)runes::max(*escaped, current);
                break;
            case 2:
                (void)runes::abs(*escaped);
                break;
            case 3:
                (void)runes::clamp(current, *escaped, current);
                break;
            case 4:
                (void)runes::scale(*escaped, 2.f);
                break;
            case 5:
                (void)runes::dot(current, *escaped);
                break;
            case 6:
                (void)runes::cross(*escaped, current);
                break;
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
    auto out = device.create_buffer<float>(2);
    auto pipeline = require(device.compile(order));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, out), 1));
    require(require(device.submit(std::move(commands))).wait());
    check(require(out.download()) == std::vector<float>{1.f, 0.f}, "dot changed reduction order or zero-vector result");
}

template <typename X, typename Y>
concept HasPow = requires(X x, Y y) { runes::pow(x, y); };
template <typename X>
concept HasLog2 = requires(X x) {
    runes::log2(x);
    runes::exp2(x);
};
static_assert(HasPow<Float, float> && HasPow<float, Float> && HasPow<Float3, float3>);
static_assert(!HasPow<Float, UInt> && !HasPow<Float3, Float2> && HasPow<float, float>);
static_assert(HasLog2<Float> && HasLog2<Float4> && !HasLog2<UInt> && !HasLog2<dsl::Value<float3x3>>);

template <typename A, typename B, typename C>
concept HasFma = requires(A a, B b, C c) { runes::fma(a, b, c); };
template <typename T>
concept HasDeterminant = requires(T m) { runes::determinant(m); };
static_assert(HasFma<Float, float, float> && HasFma<float, Float, float> && HasFma<float, float, Float>);
static_assert(HasFma<Float3, float3, Float3> && HasFma<float, float, float>);
static_assert(!HasFma<Float, Float, UInt> && !HasFma<Float3, Float2, Float3>);
static_assert(!HasFma<dsl::Value<float3x3>, dsl::Value<float3x3>, dsl::Value<float3x3>>);
static_assert(HasDeterminant<dsl::Value<float2x2>> && HasDeterminant<dsl::Value<float3x3>> &&
              HasDeterminant<dsl::Value<float4x4>> && !HasDeterminant<Float4> && HasDeterminant<float3x3>);

void fused_contracts() {
    Kernel1D kernel = [](BufferRead<float> in, BufferWrite<float> out) {
        out.write(0u, runes::fma(in.read(0u), in.read(1u), in.read(2u)));
    };
    const auto &function = runes::tests::executable(kernel);
    const auto found = std::find_if(function.nodes.begin(), function.nodes.end(), [](const auto &n) {
        return n.kind == ir::NodeKind::intrinsic && n.intrinsic == runes::IntrinsicOp::fma;
    });
    check(found != function.nodes.end(), "fma was not recorded as an intrinsic");
    const auto id = found->id;
    check(ir::dump(function).find("[op=fma]") != std::string::npos, "math dump omits fma");
    auto changed = function;
    changed.node(id).operands[2] = found->operands[0];
    require(ir::validate(changed));
    check(ir::stable_hash(changed) != ir::stable_hash(function), "fma addend is missing from hash");
    changed.node(id).operands[2] = ir::invalid_node;
    check(!ir::validate(changed), "fma accepted a missing addend");
    changed = function;
    changed.node(id).operands[2] = std::find_if(function.nodes.begin(), function.nodes.end(), [](const auto &n) {
                                       return n.type == runes::type_of<std::uint32_t>();
                                   })->id;
    check(!ir::validate(changed), "fma accepted an integer addend");
    changed = function;
    changed.node(id).operands[3] = found->operands[0];
    check(!ir::validate(changed), "fma accepted an extra operand");
#ifdef RUNES_TEST_MSL
    check(require(codegen::compile_msl(function)).source.find("fma(") != std::string::npos, "MSL fma lowering missing");
#endif
#ifdef RUNES_TEST_SPIRV
    for (bool fast_math : {false, true}) {
        const auto spirv = require(codegen::compile_spirv(function, {.fast_math = fast_math}));
        const auto fma = spirv.assembly.find(" Fma ");
        check(fma != std::string::npos, "SPIR-V fma lowering missing");
        const auto line = spirv.assembly.rfind('\n', fma) + 1;
        const auto result = spirv.assembly.substr(line, spirv.assembly.find(' ', line) - line);
        check(spirv.assembly.find("OpDecorate " + result + " NoContraction") != std::string::npos,
              "SPIR-V fma lost explicit fusion");
    }
#endif
    std::optional<Value<float>> escaped;
    Kernel1D first = [&] { escaped.emplace(def(1.f)); };
    for (unsigned slot = 0; slot < 3; ++slot) {
        Kernel1D bad = [&] {
            Value<float> current = def(2.f);
            (void)runes::fma(slot == 0 ? *escaped : current, slot == 1 ? *escaped : current,
                             slot == 2 ? *escaped : current);
        };
        check(bad.build_error().has_value(), "fused math accepted a foreign recording context");
    }
}

template <typename V> void fused_values(Device &device) {
    constexpr std::array cases{float4{4097.f, 4097.f, 4096.f, 4098.f},
                               float4{4096.f, 4098.f, 4097.f, 4097.f},
                               float4{-4097.f, 4097.f, -4096.f, 4098.f},
                               float4{41563.4f, -5643.727f, 7706.415f, -30438.8f},
                               float4{7706.415f, -24871.969f, 33962.035f, -5643.727f},
                               float4{33962.035f, -30438.8f, 41563.4f, -24871.969f}};
    const auto component = []<typename T>(T &value, unsigned lane) -> decltype(auto) {
        if constexpr (std::same_as<std::remove_cv_t<T>, float>)
            return (value);
        else
            return (value[lane]);
    };
    std::array<V, cases.size() * 4> inputs{};
    for (unsigned i = 0; i < cases.size(); ++i)
        for (unsigned lane = 0; lane < runes::type_of<V>().lanes; ++lane)
            for (unsigned operand = 0; operand < 4; ++operand)
                component(inputs[4 * i + operand], lane) = cases[(i + lane) % cases.size()][operand];
    Kernel1D kernel = [](BufferRead<V> in, BufferWrite<V> out) {
        const auto i = dispatch_id().x;
        Var<V> a = in.read(4u * i), b = in.read(4u * i + 1u);
        Var<V> c = in.read(4u * i + 2u), d = in.read(4u * i + 3u);
        const auto fused = runes::fma(a.load(), b.load(), -(c.load() * d.load()));
        a.store(V{});
        b.store(V{});
        c.store(V{});
        d.store(V{});
        out.write(i, fused);
    };
    auto input = require(device.create_buffer<V>(std::span{inputs}));
    auto output = device.create_buffer<V>(cases.size());
    for (bool fast_math : {false, true}) {
        auto pipeline = require(device.compile(kernel, {.fast_math = fast_math}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(cases.size())));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (unsigned i = 0; i < cases.size(); ++i) {
            for (unsigned lane = 0; lane < runes::type_of<V>().lanes; ++lane) {
                const auto &v = cases[(i + lane) % cases.size()];
                const float cd = v[2] * v[3];
                check(component(values[i], lane) == std::fma(v[0], v[1], -cd),
                      "fma lost single-rounding semantics or value snapshot");
            }
        }
    }
}

template <std::size_t N> void determinant_values(Device &device) {
    using Matrix = FloatMatrix<N>;
    std::vector<Matrix> inputs(1); // Singular zero matrix.
    Matrix identity;
    for (unsigned i = 0; i < N; ++i) identity.columns[i][i] = 1.f;
    inputs.push_back(identity);
    for (unsigned a = 0; a < N; ++a)
        for (unsigned b = a + 1; b < N; ++b) {
            auto shear = identity;
            shear.columns[a][a] = shear.columns[b][b] = 4097.f;
            shear.columns[b][a] = 4096.f;
            shear.columns[a][b] = 4098.f;
            inputs.push_back(shear);
            std::swap(shear.columns[a], shear.columns[b]);
            inputs.push_back(shear);
        }
    unsigned random = 73;
    for (unsigned i = 0; i < 32; ++i) {
        Matrix dense;
        for (auto &column : dense.columns)
            for (auto &element : column.data) {
                random = random * 1664525u + 1013904223u;
                element = float(int((random >> 24) % 9) - 4);
            }
        inputs.push_back(dense);
    }
    Kernel1D kernel = [](BufferRead<Matrix> in, BufferWrite<float> out) {
        const auto i = dispatch_id().x;
        Var<Matrix> matrix = in.read(i);
        const auto result = runes::determinant(matrix.load());
        dsl::Value<Matrix> zero;
        matrix.store(zero);
        out.write(i, result);
    };
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
    auto input = require(device.create_buffer<Matrix>(std::span{inputs}));
    auto output = device.create_buffer<float>(inputs.size());
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(inputs.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < inputs.size(); ++i) {
        // Independent Leibniz expansion in FP64, rather than the GPU's cofactors.
        std::array<unsigned, N> permutation{};
        for (unsigned j = 0; j < N; ++j) permutation[j] = j;
        double expected = 0.;
        do {
            double product = 1.;
            unsigned inversions = 0;
            for (unsigned row = 0; row < N; ++row) {
                product *= inputs[i].columns[permutation[row]][row];
                for (unsigned j = row + 1; j < N; ++j) inversions += permutation[row] > permutation[j];
            }
            expected += inversions % 2 ? -product : product;
        } while (std::next_permutation(permutation.begin(), permutation.end()));
        check(values[i] == float(expected), "determinant differs from the FP64 reference or lost its snapshot");
    }
    std::optional<Value<Matrix>> escaped;
    Kernel1D first = [&](BufferRead<Matrix> in) { escaped.emplace(in.read(0u)); };
    Kernel1D bad = [&] { (void)runes::determinant(*escaped); };
    check(bad.build_error().has_value(), "determinant accepted a foreign recording context");
}

void contracts() {
    Kernel1D kernel = [](BufferWrite<float> out) { out.write(0u, sqrt(def(4.f))); };
    check(!kernel.build_error(), "math recording failed");
    const auto &function = runes::tests::executable(kernel);
    const auto found = std::find_if(function.nodes.begin(), function.nodes.end(),
                                    [](const auto &n) { return n.kind == ir::NodeKind::intrinsic; });
    check(found != function.nodes.end(), "math was not recorded as an intrinsic");
    const auto id = found->id;
    check(!found->location.file.empty(), "math diagnostic has no source location");
    check(ir::dump(function).find("[op=sqrt]") != std::string::npos, "math dump omits operation");
    auto different = function;
    different.node(id).intrinsic = runes::IntrinsicOp::sin;
    require(ir::validate(different));
    check(ir::stable_hash(function) != ir::stable_hash(different), "math operation is missing from hash");
    for (const auto operation : {runes::IntrinsicOp::pow, runes::IntrinsicOp::exp2, runes::IntrinsicOp::log2}) {
        auto candidate = function;
        candidate.node(id).intrinsic = operation;
        if (operation == runes::IntrinsicOp::pow) candidate.node(id).operands[1] = found->operands[0];
        require(ir::validate(candidate));
#ifdef RUNES_TEST_MSL
        require(codegen::compile_msl(candidate));
#endif
#ifdef RUNES_TEST_SPIRV
        require(codegen::compile_spirv(candidate));
#endif
        check(ir::stable_hash(candidate) != ir::stable_hash(function), "color intrinsic missing from hash");
        if (operation == runes::IntrinsicOp::pow)
            candidate.node(id).operands[1] = ir::invalid_node;
        else
            candidate.node(id).operands[1] = found->operands[0];
        check(!ir::validate(candidate), "color intrinsic accepted incorrect arity");
    }
    auto invalid = function;
    invalid.node(id).intrinsic = static_cast<runes::IntrinsicOp>(255);
    check(!ir::validate(invalid), "unknown intrinsic accepted");
    invalid = function;
    invalid.node(id).intrinsic = runes::IntrinsicOp::atan2;
    check(!ir::validate(invalid), "atan2 accepted a missing operand");
    invalid = function;
    invalid.node(id).operands[1] = found->operands[0];
    check(!ir::validate(invalid), "unary math accepted an extra operand");
    invalid = function;
    invalid.node(id).type = runes::type_of<std::uint32_t>();
    check(!ir::validate(invalid), "math accepted an integer result");
    invalid = function;
    invalid.node(id).operands[0] = id;
    check(!ir::validate(invalid), "math expression cycle accepted");
    invalid = function;
    auto &statements = invalid.block(invalid.entry_block).statements;
    std::swap(statements[0], statements[1]);
    check(!ir::validate(invalid), "math accepted a source local before its declaration");
#ifdef RUNES_TEST_MSL
    const auto msl = require(codegen::compile_msl(function));
    check(msl.source.find("sqrt(") != std::string::npos, "MSL math lowering missing");
#endif
#ifdef RUNES_TEST_SPIRV
    auto spirv = require(codegen::compile_spirv(function));
    check(spirv.assembly.find("GLSL.std.450") != std::string::npos, "SPIR-V math import missing");
#endif
    std::optional<Value<float>> escaped;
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
    require(commands.dispatch(pipeline(input, output), static_cast<std::uint32_t>(inputs.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto x = inputs[i];
        const std::array expected{std::sqrt(x),
                                  std::sin(x),
                                  std::cos(x),
                                  std::floor(-x),
                                  std::atan2(x - 2.f, 1.f - x),
                                  std::acos(x / 4.f - 1.f),
                                  std::exp(x / 4.f),
                                  1.f,
                                  std::exp2(x / 4.f),
                                  std::log2(x + 1.f),
                                  std::pow(x, 1.f / 2.4f)};
        for (std::size_t k = 0; k < expected.size(); ++k) {
            near(values[i * 11 + k], expected[k], "scalar math");
        }
    }
}

template <typename V> void acos_accuracy(Device &device) {
    constexpr auto lanes = runes::type_of<V>().lanes;
    std::vector<float> samples;
    for (int i = -16384; i <= 16384; ++i) samples.push_back(static_cast<float>(i) / 16384.f);
    for (const auto boundary : {-1.f, -.5f, 0.f, .5f, 1.f}) {
        for (const auto direction : {-1.f, 1.f}) {
            const auto adjacent = std::nextafter(boundary, direction);
            if (adjacent >= -1.f && adjacent <= 1.f) samples.push_back(adjacent);
        }
    }
    samples.push_back(-0.f);
    std::vector<V> packed((samples.size() + lanes - 1) / lanes);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if constexpr (lanes == 1)
            packed[i] = samples[i];
        else
            packed[i / lanes][i % lanes] = samples[i];
    }
    Kernel1D kernel = [](BufferRead<V> input, BufferWrite<V> output) {
        const auto i = dispatch_id().x;
        output.write(i, acos(input.read(i)));
    };
#ifdef RUNES_TEST_SPIRV
    const auto strict = require(codegen::compile_spirv(runes::tests::executable(kernel)));
    const auto fast = require(codegen::compile_spirv(runes::tests::executable(kernel), {.fast_math = true}));
    check(strict.assembly.find(" Acos ") == std::string::npos &&
              strict.assembly.find("NoContraction") != std::string::npos &&
              fast.assembly.find(" Acos ") != std::string::npos,
          "acos did not select the requested strict/native lowering");
#endif
    auto input = require(device.create_buffer<V>(std::span{packed}));
    auto output = device.create_buffer<V>(packed.size());
    double maximum_error = 0.;
    for (const bool optimize : {false, true}) {
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(input, output), static_cast<std::uint32_t>(packed.size())));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const float actual = [&] {
                if constexpr (lanes == 1)
                    return values[i];
                else
                    return values[i / lanes][i % lanes];
            }();
            const double expected = std::acos(static_cast<double>(samples[i]));
            const auto error = std::abs(static_cast<double>(actual) - expected);
            maximum_error = std::max(maximum_error, error);
            check(std::isfinite(actual) && error <= 2e-6 * std::abs(expected),
                  "acos exceeded the double-reference error bound near an endpoint or across its domain");
        }
    }
    std::cout << "acos lanes=" << static_cast<unsigned>(lanes) << " samples=" << samples.size()
              << " max_abs_error=" << maximum_error << '\n';
}

template <typename V> void vector_math(Device &device, const std::array<V, 2> &inputs) {
    Kernel1D kernel = [](BufferRead<V> in, BufferWrite<V> out) {
        const auto i = dispatch_id().x;
        const auto x = in.read(i);
        const auto base = i * 10u;
        out.write(base, sqrt(x));
        out.write(base + 1u, sin(x));
        out.write(base + 2u, cos(x));
        out.write(base + 3u, floor(-x));
        V signs{}, divisor{}, scale{};
        for (std::size_t c = 0; c < runes::type_of<V>().lanes; ++c) {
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
    require(commands.dispatch(pipeline(input, output), 2u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        for (std::size_t c = 0; c < runes::type_of<V>().lanes; ++c) {
            const auto x = inputs[i][c];
            const std::array expected{std::sqrt(x),
                                      std::sin(x),
                                      std::cos(x),
                                      std::floor(-x),
                                      std::atan2(x, c % 2 ? 1.f : -1.f),
                                      std::acos(x / 8.f),
                                      std::exp(x / 4.f),
                                      std::exp2(x / 4.f),
                                      std::log2(x),
                                      std::pow(x, c % 2 ? 1.f : -1.f)};
            for (std::size_t k = 0; k < expected.size(); ++k) {
                near(values[i * 10 + k][c], expected[k], "vector math");
            }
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
    require(classify_commands.dispatch(classifier(special_input, flags), 2u));
    require(require(device.submit(std::move(classify_commands))).wait());
    const auto result = require(flags.download());
    check(result[0] == uint3{0u, 0u, 0u} && result[1] == uint3{1u, 1u, 1u}, "isfinite misclassified f32 values");
}

void snapshots(Device &device) {
    Callable<float(float)> length = [](Float x) { return sqrt(x * x + 1.f); };
    Kernel1D kernel = [length](BufferReadWrite<float> values, BufferWrite<float> out) {
        Var<float> x = values.read(0u);
        const auto saved = sqrt(x.load());
        const auto called = length(x.load());
        x.store(9.f);
        values.write(0u, 16.f);
        out.write(0u, saved);
        out.write(1u, called);
        for_(3u, [&](UInt i) {
            x.store(cast<float>(i + 1u));
            out.write(i + 2u, sqrt(x.load() * x.load()));
        });
        if_(x.load() > 0.f, [&] { out.write(5u, length(x.load())); });
    };
    const std::array initial{4.f};
    auto input = require(device.create_buffer<float>(std::span{initial}));
    auto output = device.create_buffer<float>(6);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const std::array expected{2.f, std::sqrt(17.f), 1.f, 2.f, 3.f, std::sqrt(10.f)};
    for (std::size_t k = 0; k < expected.size(); ++k) {
        near(values[k], expected[k], "math snapshot/callable/loop");
    }
}
void polynomial_values(Device &device) {
    constexpr std::array coefficients{1.f, 2.f, 3.f};
    Kernel1D kernel = [coefficients](BufferWrite<float> output) {
        Var<float> x = 2.f;
        auto value = horner(x.load(), coefficients);
        x.store(3.f);
        output.write(0u, value);
        output.write(1u, horner(x.load(), coefficients));
        output.write(2u, horner(x.load() + 1.f, coefficients));
        output.write(3u, horner(x.load(), std::array{7.f}));
    };
    check(!kernel.build_error(), "Horner expression failed to record");
    std::size_t declarations = 0, assignments = 0;
    for (const auto &block : runes::tests::executable(kernel).blocks) {
        for (const auto &statement : block.statements) {
            declarations += statement.kind == ir::StatementKind::declare_local;
            assignments += statement.kind == ir::StatementKind::assign_local;
        }
    }
    // x, four explicit loads, four polynomial results, and x+1 are the only locals.
    check(declarations == 10 && assignments == 1, "Horner emitted intermediate locals beyond explicit snapshots");
    auto output = device.create_buffer<float>(4);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    auto submitted = require(device.submit(std::move(commands)));
    require(submitted.wait());
    auto values = require(output.download());
    constexpr std::array expected{17.f, 34.f, 57.f, 7.f};
    for (std::size_t j = 0; j < expected.size(); ++j) near(values[j], expected[j], "Horner values and snapshots");
}
} // namespace

int main(int argc, char **argv) {
    try {
        contracts();
        fused_contracts();
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        mixed_operands(*device);
        ordered_values(*device);
        ordered_values(*device, true);
        composed_vectors<float2>(*device);
        composed_vectors<float3>(*device);
        composed_vectors<float4>(*device);
        composed_contracts(*device);
        expression_arguments(*device);
        scalar_values(*device);
        acos_accuracy<float>(*device);
        acos_accuracy<float2>(*device);
        acos_accuracy<float3>(*device);
        acos_accuracy<float4>(*device);
        fused_values<float>(*device);
        fused_values<float2>(*device);
        fused_values<float3>(*device);
        fused_values<float4>(*device);
        determinant_values<2>(*device);
        determinant_values<3>(*device);
        determinant_values<4>(*device);
        vector_values(*device);
        snapshots(*device);
        polynomial_values(*device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
