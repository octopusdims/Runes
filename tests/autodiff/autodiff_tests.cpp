#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#include "autodiff/normalized.hpp"
#include <runes/autodiff.hpp>
#include <runes/autodiff/transform.hpp>
#include <runes/compute.hpp>
#include <runes/dsl/subgroup.hpp>
#include <runes/dsl/tile.hpp>
#include <runes/math.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

using namespace runes;
namespace {
void check(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}
template <class T> T take(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
void take(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
}
void near(double actual, double expected, double absolute = 2e-4, double relative = 3e-4) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > absolute + relative * std::abs(expected))
        throw std::runtime_error("AD numeric mismatch: " + std::to_string(actual) + " vs " + std::to_string(expected));
}
template <class C>
concept CanJvp = requires(const C &value) { ad::jvp(value); };
template <class C>
concept CanVjp = requires(const C &value) { ad::vjp(value); };
template <class C>
concept CanGrad = requires(const C &value) { ad::grad(value); };
static_assert(CanJvp<Callable<float(float)>> && CanVjp<Callable<float3(float2, float)>>);
static_assert(CanJvp<Callable<Float(Float)>> && CanVjp<Callable<Float(Float)>> && CanGrad<Callable<Float(Float)>>);
static_assert(CanJvp<Callable<float()>> && CanVjp<Callable<float()>> && CanGrad<Callable<float()>>);
static_assert(!CanJvp<Callable<void(float)>> && !CanJvp<Callable<float(float &)>>);
static_assert(!CanJvp<Callable<float(std::uint32_t)>> && !CanJvp<Callable<float(BufferRead<float>)>>);
static_assert(!CanJvp<Callable<float2x2(float)>> && !CanJvp<Callable<float(float2x2)>>);
static_assert(!CanJvp<Callable<Struct<float, float>(float)>> && !CanJvp<Callable<float(Struct<float>)>>);
static_assert(!CanGrad<Callable<float2(float)>>);
static_assert(!CanJvp<ad::JvpCallable<float(float)>> && !CanVjp<ad::VjpCallable<float(float)>>);
static_assert(!CanGrad<ad::GradCallable<float(float)>>);
static_assert(!std::is_default_constructible_v<ad::JvpCallable<float(float)>>);
static_assert(std::is_copy_constructible_v<ad::JvpCallable<float(float)>>);

template <class T>
void unsupported(const std::expected<T, Error> &result, std::string_view label, bool located = false) {
    check(!result, std::string(label) + " was accepted");
    check(result.error().code == ErrorCode::unsupported, std::string(label) + ": " + result.error().describe());
    check(!result.error().message.empty(), std::string(label) + " lost its reason");
    if (located)
        check(!result.error().location.file.empty() && result.error().location.line != 0,
              std::string(label) + " lost source position");
}
void report(const ad::TransformReport &r, ad::Mode mode) {
    check(r.mode == mode, "wrong AD report mode");
    check(r.source_functions && r.source_nodes && r.generated_nodes && r.generated_statements,
          "AD report omitted actual source/generated counts");
    check(std::isfinite(r.transform_ms) && r.transform_ms >= 0, "invalid AD transform timing");
}
template <class K, class... A> void dispatch(Device &device, const K &kernel, std::uint32_t count, A &&...args) {
    check(!kernel.build_error(), kernel.build_error() ? kernel.build_error()->describe() : "");
    auto pipeline = take(device.compile(kernel, {.fast_math = false}));
    CommandEncoder encoder;
    take(encoder.dispatch(pipeline(std::forward<A>(args)...), count));
    take(take(device.submit(std::move(encoder))).wait());
}

// Analytic FP64 and FP64 central differences are independent of both AD modes.
// Runtime buffer inputs prevent these kernels from becoming constant-only tests.
template <class F, class D>
void scalar_case(Device &device, std::string_view label, const Callable<float(float)> &source,
                 const std::vector<float> &samples, F oracle, D derivative, ad::TransformOptions options = {}) {
    auto jvp = take(ad::jvp(source, options));
    auto vjp = take(ad::vjp(source, options));
    auto grad = take(ad::grad(source, options));
    report(jvp.report(), ad::Mode::jvp);
    report(vjp.report(), ad::Mode::vjp);
    report(grad.report(), ad::Mode::grad);
    check(jvp.report().primal_storage == options.primal_storage &&
              vjp.report().primal_storage == options.primal_storage &&
              grad.report().primal_storage == options.primal_storage,
          "AD storage policy report mismatch");
    auto input = take(device.create_buffer<float>(std::span<const float>{samples}));
    auto output = device.create_buffer<float>(samples.size() * 6);
    Kernel1D kernel = [jvp, vjp, grad, source](BufferRead<float> input, BufferWrite<float> output) {
        const auto i = dispatch_id().x;
        const auto x = input.read(i);
        const auto j = jvp(x, .375f);
        const auto v = vjp(x, -.75f);
        const auto g = grad(x);
        output.write(i * 6u, j.template get<0>());
        output.write(i * 6u + 1u, j.template get<1>());
        output.write(i * 6u + 2u, v.template get<0>());
        output.write(i * 6u + 3u, v.template get<1>());
        output.write(i * 6u + 4u, g.template get<0>());
        output.write(i * 6u + 5u, source(x));
    };
    dispatch(device, kernel, std::uint32_t(samples.size()), input, output);
    const auto values = take(output.download());
    for (std::size_t i = 0; i != samples.size(); ++i) {
        const double x = samples[i], f = oracle(x), d = derivative(x), h = 1e-6;
        near((oracle(x + h) - oracle(x - h)) / (2 * h), d, 3e-7, 3e-7);
        near(values[6 * i], f);
        near(values[6 * i + 1], .375 * d);
        near(values[6 * i + 2], f);
        near(values[6 * i + 3], -.75 * d);
        near(values[6 * i + 4], d);
        near(values[6 * i + 5], f);
        near(values[6 * i + 1] * -.75, values[6 * i + 3] * .375);
    }
    std::cout << "scalar=" << label << " samples=" << samples.size()
              << " generated_jvp=" << jvp.report().generated_nodes << " generated_vjp=" << vjp.report().generated_nodes
              << '\n';
    if (options.primal_storage == ad::PrimalStorage::save_all)
        scalar_case(device, label, source, samples, oracle, derivative,
                    {.primal_storage = ad::PrimalStorage::recompute_bounded});
}

void unselected_branch_merge(Device &device) {
    for (bool zero_in_then : {false, true}) {
        Callable<float(float)> source = [=](Float x) {
            Var<float> root = 0.f;
            if_else(zero_in_then ? x >= 0.f : x > 0.f, [&] { root = sqrt(x); }, [&] { root = sqrt(-x); });
            return runes::max(snapshot(root), 1.f);
        };
        scalar_case(
            device, "unselected-branch-merge", source, {-4.f, 0.f, 4.f},
            [](double x) { return std::max(std::sqrt(std::abs(x)), 1.); },
            [](double x) { return std::abs(x) < 1 ? 0. : std::copysign(.5 / std::sqrt(std::abs(x)), x); });
    }
}

void elementary_and_storage(Device &device) {
    Callable<float(float)> arithmetic = [](Float x) {
        return sqrt(x) + sin(x) + cos(x) + exp(x * .25f) + exp2(x * .5f) + log2(x) + fma(x, x, .25f) - x / (x + 1.f);
    };
    scalar_case(
        device, "elementary", arithmetic, {.125f, .75f, 1.25f, 2.f},
        [](double x) {
            return std::sqrt(x) + std::sin(x) + std::cos(x) + std::exp(x * .25) + std::exp2(x * .5) + std::log2(x) +
                   std::fma(x, x, .25) - x / (x + 1);
        },
        [](double x) {
            return .5 / std::sqrt(x) + std::cos(x) - std::sin(x) + .25 * std::exp(x * .25) +
                   .5 * std::log(2.) * std::exp2(x * .5) + 1 / (x * std::log(2.)) + 2 * x - 1 / ((x + 1) * (x + 1));
        });
    Callable<float(float)> versions = [](Float x) {
        Var<float> value = x;
        const auto old = value.load();
        value.store(value.load() * value.load());
        const auto squared = value.load();
        value.store(squared * squared);
        return value.load() + old + squared;
    };
    scalar_case(
        device, "mutable-snapshots", versions, {-1.5f, -.25f, .5f, 2.f},
        [](double x) { return x * x * x * x + x + x * x; }, [](double x) { return 4 * x * x * x + 1 + 2 * x; });
    Callable<float(float)> zero = [](Float x) {
        Var<float> local;
        local.store(local.load() + x);
        return local.load() * x;
    };
    scalar_case(
        device, "default-zero", zero, {-2.f, -.125f, .75f}, [](double x) { return x * x; },
        [](double x) { return 2 * x; });
    int recordings = 0;
    Callable<float(float)> square = [&recordings](Float x) {
        ++recordings;
        return x * x;
    };
    Callable<float(float)> nested = [square](Float x) {
        const auto first = square(x);
        return first + square(x + 1.f);
    };
    const auto nested_jvp = take(ad::jvp(nested));
    check(nested_jvp.report().source_functions == 2 && nested_jvp.report().expanded_calls == 2,
          "nested call accounting changed");
    scalar_case(
        device, "nested-calls", nested, {-1.25f, .25f, 1.75f}, [](double x) { return x * x + (x + 1) * (x + 1); },
        [](double x) { return 4 * x + 2; });
    check(recordings == 1, "differentiation reran the host Callable definition");
}

void branches_and_loops(Device &device) {
    Callable<float(float)> branch = [](Float x) {
        Var<float> changed = x;
        const auto positive = changed.load() > 0.f;
        changed.store(-x);
        Var<float> output;
        if_else(
            positive,
            [&] {
                const auto root = sqrt(x);
                output.store(root * root + root);
            },
            [&] {
                const auto root = sqrt(-x);
                output.store(root * root * root);
            });
        return output.load() + changed.load();
    };
    scalar_case(
        device, "saved-predicate-and-branch-primal", branch, {-4.f, -.25f, .25f, 4.f},
        [](double x) { return x > 0 ? std::sqrt(x) : std::pow(-x, 1.5) - x; },
        [](double x) { return x > 0 ? .5 / std::sqrt(x) : -1.5 * std::sqrt(-x) - 1; });
    Callable<float(float)> nested = [](Float x) {
        Var<float> y = x;
        if_else(
            x > .5f, [&] { y.store(sqrt(x)); },
            [&] { if_else(x > 0.f, [&] { y.store(exp(x)); }, [&] { y.store(sqrt(-x)); }); });
        return y.load();
    };
    scalar_case(
        device, "nested-branches", nested, {-2.f, -.25f, .25f, 1.f},
        [](double x) { return x > .5  ? std::sqrt(x)
                              : x > 0 ? std::exp(x)
                                      : std::sqrt(-x); },
        [](double x) { return x > .5  ? .5 / std::sqrt(x)
                              : x > 0 ? std::exp(x)
                                      : -.5 / std::sqrt(-x); });
    Callable<float(float)> missing_else = [](Float x) {
        Var<float> y = x;
        if_(x > 0.f, [&] { y.store(x * x); });
        return y.load();
    };
    scalar_case(
        device, "missing-else-merge", missing_else, {-2.f, .25f, 2.f}, [](double x) { return x > 0 ? x * x : x; },
        [](double x) { return x > 0 ? 2 * x : 1.; });
    for (const auto iterations : {0u, 1u, 4u}) {
        Callable<float(float)> loop = [iterations](Float x) {
            Var<float> value = x;
            for_(iterations, [&](UInt) { value.store(value.load() * x + 1.f); });
            return value.load();
        };
        scalar_case(
            device, "static-loop-" + std::to_string(iterations), loop, {-.5f, .25f, 1.25f},
            [iterations](double x) {
                double v = x;
                for (unsigned i = 0; i != iterations; ++i) v = v * x + 1;
                return v;
            },
            [iterations](double x) {
                double v = x, d = 1;
                for (unsigned i = 0; i != iterations; ++i) {
                    d = d * x + v;
                    v = v * x + 1;
                }
                return d;
            });
        check(take(ad::jvp(loop)).report().unrolled_iterations == iterations, "wrong static loop count");
    }
    Callable<std::uint32_t(std::uint32_t)> bound = [](UInt x) { return x + 1u; };
    Callable<float(float)> nested_loop = [bound](Float x) {
        Var<float> value = x;
        for_(bound(1u), [&](UInt) { for_(bound(2u), [&](UInt) { value.store(value.load() + x); }); });
        return value.load();
    };
    scalar_case(
        device, "nested-static-helper-bounds", nested_loop, {-.5f, .25f, 2.f}, [](double x) { return 7 * x; },
        [](double) { return 7.; });
    check(take(ad::vjp(nested_loop)).report().unrolled_iterations == 8,
          "nested unroll count omitted outer or inner iterations");
    unsupported(ad::jvp(nested_loop, {.max_total_unrolled_iterations = 7}), "total loop budget");
    unsupported(ad::jvp(nested_loop, {.max_loop_iterations = 1}), "per-loop budget");
}

void masked_shift_loop_bounds(Device &device) {
    for (const auto shift : {32u, 33u, 35u, 63u, 0xffffffffu}) {
        Callable<float(float)> unsigned_bound = [shift](Float x) {
            const auto count = ((def(1u) << shift) & 7u) + ((def(32u) >> shift) & 7u);
            Var<float> value = x * x;
            for_(count, [&](UInt) { value.store(value.load() + x * x); });
            return value.load();
        };
        const auto count = ((1u << (shift & 31u)) & 7u) + ((32u >> (shift & 31u)) & 7u);
        scalar_case(
            device, "unsigned-masked-shift-bound", unsigned_bound, {-.5f, .25f, 1.25f},
            [count](double x) { return (count + 1) * x * x; }, [count](double x) { return 2 * (count + 1) * x; });
        check(take(ad::jvp(unsigned_bound)).report().unrolled_iterations == count,
              "unsigned masked shift changed the static loop count");
    }
}

std::array<double, 3> vector_function(std::array<double, 3> x) {
    return {x[0] * x[1] + x[2], x[0] * x[2], x[1] * x[1] + x[2] * x[2]};
}
void vectors(Device &device, ad::TransformOptions options = {}) {
    Callable<float3(float2, float)> source = [](Float2 a, Float z) {
        const auto x = extract<0>(a), y = extract<1>(a);
        return make_float3(x * y + z, x * z, y * y + z * z);
    };
    const auto jvp = take(ad::jvp(source, options));
    const auto vjp = take(ad::vjp(source, options));
    const std::vector<float3> samples{{1.f, 2.f, .5f}, {-.75f, .25f, 1.5f}};
    auto input = take(device.create_buffer<float3>(std::span<const float3>{samples}));
    auto output = device.create_buffer<float>(samples.size() * 12);
    Kernel1D kernel = [jvp, vjp](BufferRead<float3> input, BufferWrite<float> output) {
        const auto i = dispatch_id().x;
        const auto v = input.read(i);
        const auto a = make_float2(extract<0>(v), extract<1>(v));
        const auto z = extract<2>(v);
        const auto j = jvp(a, z, Float2{float2{.25f, -.5f}}, .125f);
        const auto r = vjp(a, z, Float3{float3{.5f, -.75f, 1.25f}});
        const auto p = j.template get<0>(), d = j.template get<1>(), q = r.template get<0>();
        const auto da = r.template get<1>();
        output.write(i * 12u, extract<0>(p));
        output.write(i * 12u + 1u, extract<1>(p));
        output.write(i * 12u + 2u, extract<2>(p));
        output.write(i * 12u + 3u, extract<0>(d));
        output.write(i * 12u + 4u, extract<1>(d));
        output.write(i * 12u + 5u, extract<2>(d));
        output.write(i * 12u + 6u, extract<0>(q));
        output.write(i * 12u + 7u, extract<1>(q));
        output.write(i * 12u + 8u, extract<2>(q));
        output.write(i * 12u + 9u, extract<0>(da));
        output.write(i * 12u + 10u, extract<1>(da));
        output.write(i * 12u + 11u, r.template get<2>());
    };
    dispatch(device, kernel, std::uint32_t(samples.size()), input, output);
    const auto actual = take(output.download());
    constexpr std::array<double, 3> tangent{.25, -.5, .125}, seed{.5, -.75, 1.25};
    for (std::size_t i = 0; i != samples.size(); ++i) {
        const double x = samples[i][0], y = samples[i][1], z = samples[i][2];
        const auto p = vector_function({x, y, z});
        const std::array<double, 3> j{y * tangent[0] + x * tangent[1] + tangent[2], z * tangent[0] + x * tangent[2],
                                      2 * y * tangent[1] + 2 * z * tangent[2]};
        const std::array<double, 3> v{y * seed[0] + z * seed[1], x * seed[0] + 2 * y * seed[2],
                                      seed[0] + x * seed[1] + 2 * z * seed[2]};
        const double h = 1e-6;
        const auto plus = vector_function({x + h * tangent[0], y + h * tangent[1], z + h * tangent[2]});
        const auto minus = vector_function({x - h * tangent[0], y - h * tangent[1], z - h * tangent[2]});
        double lhs = 0, rhs = 0;
        for (std::size_t k = 0; k != 3; ++k) {
            near((plus[k] - minus[k]) / (2 * h), j[k], 1e-8, 1e-8);
            near(actual[i * 12 + k], p[k]);
            near(actual[i * 12 + 3 + k], j[k]);
            near(actual[i * 12 + 6 + k], p[k]);
            near(actual[i * 12 + 9 + k], v[k]);
            lhs += actual[i * 12 + 3 + k] * seed[k];
            rhs += actual[i * 12 + 9 + k] * tangent[k];
            auto axis_plus = std::array{x, y, z}, axis_minus = axis_plus;
            axis_plus[k] += h;
            axis_minus[k] -= h;
            const auto fp = vector_function(axis_plus), fm = vector_function(axis_minus);
            double fd = 0;
            for (std::size_t n = 0; n != 3; ++n) fd += seed[n] * (fp[n] - fm[n]) / (2 * h);
            near(fd, v[k], 1e-8, 1e-8);
        }
        near(lhs, rhs);
    }
    Callable<float3(float2)> repeated = [](Float2 value) {
        const auto x = extract<0>(value), y = extract<1>(value);
        const auto packed = make_float4(x, y, x, y);
        return make_float3(extract<0>(packed), extract<2>(packed), extract<1>(packed) * extract<3>(packed));
    };
    const auto repeated_vjp = take(ad::vjp(repeated, options));
    Callable<float(float3)> inactive = [](Float3 value) {
        const auto packed =
            make_float3(extract<0>(value) * extract<0>(value), sqrt(extract<1>(value)), log2(extract<2>(value)));
        return extract<0>(packed);
    };
    const auto inactive_jvp = take(ad::jvp(inactive, options));
    const auto inactive_vjp = take(ad::vjp(inactive, options));
    Callable<float4(float4)> wide = [](Float4 x) { return fma(x, x, Float4{float4{1, 2, 3, 4}}); };
    const auto wide_jvp = take(ad::jvp(wide, options));
    const auto wide_vjp = take(ad::vjp(wide, options));
    auto special = device.create_buffer<float>(18);
    Kernel1D special_kernel = [repeated_vjp, inactive_jvp, inactive_vjp, wide_jvp,
                               wide_vjp](BufferWrite<float> output) {
        const auto r = repeated_vjp(Float2{float2{2, 3}}, Float3{float3{1, 4, 2}});
        output.write(0u, extract<0>(r.template get<1>()));
        output.write(1u, extract<1>(r.template get<1>()));
        const auto i = inactive_jvp(Float3{float3{2, 0, -1}}, Float3{float3{.5f, 1, 1}});
        const auto v = inactive_vjp(Float3{float3{2, 0, -1}}, 3.f);
        output.write(2u, i.template get<0>());
        output.write(3u, i.template get<1>());
        output.write(4u, extract<0>(v.template get<1>()));
        output.write(5u, extract<1>(v.template get<1>()));
        output.write(6u, extract<2>(v.template get<1>()));
        const auto wj = wide_jvp(Float4{float4{1, -2, .5f, 3}}, Float4{float4{.5f, .25f, -1, 2}});
        const auto wv = wide_vjp(Float4{float4{1, -2, .5f, 3}}, Float4{float4{2, -1, .5f, 1}});
        output.write(7u, extract<0>(wj.template get<1>()));
        output.write(8u, extract<1>(wj.template get<1>()));
        output.write(9u, extract<2>(wj.template get<1>()));
        output.write(10u, extract<3>(wj.template get<1>()));
        output.write(11u, extract<0>(wv.template get<1>()));
        output.write(12u, extract<1>(wv.template get<1>()));
        output.write(13u, extract<2>(wv.template get<1>()));
        output.write(14u, extract<3>(wv.template get<1>()));
        output.write(15u, extract<0>(r.template get<0>()));
        output.write(16u, extract<1>(r.template get<0>()));
        output.write(17u, extract<2>(r.template get<0>()));
    };
    dispatch(device, special_kernel, 1, special);
    const auto s = take(special.download());
    const std::array<double, 18> wanted{5, 12, 4, 2, 12, 0, 0, 1, -1, -1, 12, 4, 4, .5, 6, 2, 2, 9};
    for (std::size_t i = 0; i != s.size(); ++i) near(s[i], wanted[i]);
    check(std::bit_cast<std::uint32_t>(s[5]) == 0 && std::bit_cast<std::uint32_t>(s[6]) == 0,
          "structurally inactive lanes must return positive zero, not singular derivative arithmetic");
    if (options.primal_storage == ad::PrimalStorage::save_all)
        vectors(device, {.primal_storage = ad::PrimalStorage::recompute_bounded});
}

void primal_storage_policy(Device &device) {
    Callable<float(float)> square = [](Float x) { return x * x; };
    const auto saved = take(ad::vjp(square));
    const auto replayed = take(ad::vjp(square, {.primal_storage = ad::PrimalStorage::recompute_bounded}));
    check(saved.report().recomputed_primal_lanes == 0 && replayed.report().recomputed_primal_lanes != 0,
          "storage report lost the chosen policy");
    check(replayed.report().saved_primal_lanes < saved.report().saved_primal_lanes &&
              replayed.report().saved_bytes < saved.report().saved_bytes,
          "bounded replay did not reduce logical storage");
    unsupported(ad::vjp(square, {.max_saved_bytes = replayed.report().saved_bytes}), "save-all storage budget");
    check(bool(ad::vjp(square, {.max_saved_bytes = replayed.report().saved_bytes,
                                .primal_storage = ad::PrimalStorage::recompute_bounded})),
          "replay failed its measured storage budget");
    unsupported(ad::vjp(square, {.primal_storage = static_cast<ad::PrimalStorage>(255)}), "invalid storage policy");
    Callable<float(float)> repeated = [](Float x) {
        Var<float> value = x;
        for_(4u, [&](UInt) { value.store(value.load() * value.load()); });
        return value.load();
    };
    scalar_case(
        device, "replay-tree-bound", repeated, {-.95f, .75f, 1.05f}, [](double x) { return std::pow(x, 16); },
        [](double x) { return 16 * std::pow(x, 15); });
    const auto bounded = take(ad::vjp(repeated, {.primal_storage = ad::PrimalStorage::recompute_bounded}));
    check(bounded.report().saved_primal_lanes != 0 && bounded.report().recomputed_primal_lanes != 0,
          "repeated operands bypassed bounded materialization");
    Callable<float(float)> deep = [](Float x) {
        Var<float> value = x;
        for_(64u, [&](UInt) { value.store(value.load() * value.load()); });
        return value.load();
    };
    const auto limited =
        take(ad::vjp(deep, {.max_generated_nodes = 20'000, .primal_storage = ad::PrimalStorage::recompute_bounded}));
    check(limited.report().generated_nodes < 20'000 && limited.report().saved_primal_lanes != 0,
          "bounded replay expanded a repeated-operand tree exponentially");
}

std::shared_ptr<const ast::Function> raw_versioned_source() {
    auto body = std::make_shared<ast::Function>();
    body->name = "raw_return_and_epochs";
    const SourceLocation location{
        .file = "autodiff_raw_fixture", .line = 123, .column = 7, .function = "raw_versioned_source"};
    body->nodes = {{.id = 0, .kind = ast::ExpressionKind::local, .type = runes::type_of<float>(), .location = location},
                   {.id = 1, .kind = ast::ExpressionKind::local, .type = runes::type_of<float>(), .location = location},
                   {.id = 2,
                    .kind = ast::ExpressionKind::binary,
                    .type = runes::type_of<float>(),
                    .operands = {1, 0, ast::invalid_expr, ast::invalid_expr},
                    .binary = runes::BinaryOp::multiply,
                    .location = location},
                   {.id = 3,
                    .kind = ast::ExpressionKind::constant,
                    .type = runes::type_of<float>(),
                    .immediate = {std::bit_cast<std::uint32_t>(1.f)},
                    .location = location}};
    body->blocks = {{0,
                     {{.kind = ast::StatementKind::declare_local,
                       .operands = {1, 3, ast::invalid_expr, ast::invalid_expr},
                       .location = location},
                      {.kind = ast::StatementKind::assign_local,
                       .operands = {1, 2, ast::invalid_expr, ast::invalid_expr},
                       .location = location},
                      {.kind = ast::StatementKind::assign_local,
                       .operands = {1, 2, ast::invalid_expr, ast::invalid_expr},
                       .location = location},
                      {.kind = ast::StatementKind::expression, .location = location}}}};
    auto recorded = body;
    recorded->callable = true;
    recorded->formals = {{ast::PassingMode::value, runes::type_of<float>(), 0, 0}};
    recorded->return_types = {runes::type_of<float>()};
    recorded->returns = {{{2}, location}};
    body->blocks[0].statements[3].kind = ast::StatementKind::return_values;
    take(ast::validate(*recorded));
    return recorded;
}
std::shared_ptr<const ast::Function> raw_mutable_loop_bound(bool expression_bound, bool nested_assignment,
                                                            bool immutable_bound = false) {
    auto body = std::make_shared<ast::Function>();
    body->name = "raw_mutable_loop_bound";
    const SourceLocation location{
        .file = "autodiff_raw_loop_fixture", .line = 211, .column = 3, .function = "raw_mutable_loop_bound"};
    body->nodes = {
        {.id = 0, .kind = ast::ExpressionKind::local, .type = runes::type_of<float>(), .location = location},
        {.id = 1, .kind = ast::ExpressionKind::local, .type = runes::type_of<float>(), .location = location},
        {.id = 2, .kind = ast::ExpressionKind::local, .type = runes::type_of<std::uint32_t>(), .location = location},
        {.id = 3, .kind = ast::ExpressionKind::local, .type = runes::type_of<std::uint32_t>(), .location = location},
        {.id = 4,
         .kind = ast::ExpressionKind::constant,
         .type = runes::type_of<std::uint32_t>(),
         .immediate = {0},
         .location = location},
        {.id = 5,
         .kind = ast::ExpressionKind::constant,
         .type = runes::type_of<std::uint32_t>(),
         .immediate = {1},
         .location = location},
        {.id = 6,
         .kind = ast::ExpressionKind::constant,
         .type = runes::type_of<std::uint32_t>(),
         .immediate = {3},
         .location = location},
        {.id = 7,
         .kind = ast::ExpressionKind::constant,
         .type = runes::type_of<float>(),
         .immediate = {0},
         .location = location},
        {.id = 8,
         .kind = ast::ExpressionKind::binary,
         .type = runes::type_of<float>(),
         .operands = {1, 0, ast::invalid_expr, ast::invalid_expr},
         .binary = runes::BinaryOp::add,
         .location = location},
        {.id = 9,
         .kind = ast::ExpressionKind::binary,
         .type = runes::type_of<std::uint32_t>(),
         .operands = {2, 5, ast::invalid_expr, ast::invalid_expr},
         .binary = runes::BinaryOp::subtract,
         .location = location},
        {.id = 10,
         .kind = ast::ExpressionKind::binary,
         .type = runes::type_of<std::uint32_t>(),
         .operands = {2, 4, ast::invalid_expr, ast::invalid_expr},
         .binary = runes::BinaryOp::add,
         .location = location},
        {.id = 11,
         .kind = ast::ExpressionKind::constant,
         .type = runes::type_of<bool>(),
         .immediate = {1},
         .location = location}};
    const auto limit_node = immutable_bound ? 6u : expression_bound ? 10u : 2u;
    const ast::Statement update{.kind = ast::StatementKind::assign_local,
                                .operands = {2, 9, ast::invalid_expr, ast::invalid_expr},
                                .location = location};
    const ast::Statement conditional{.kind = ast::StatementKind::if_,
                                     .operands = {11, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                                     .body = 2,
                                     .location = location};
    body->blocks = {
        {0,
         {{.kind = ast::StatementKind::declare_local,
           .operands = {1, 7, ast::invalid_expr, ast::invalid_expr},
           .location = location},
          {.kind = ast::StatementKind::declare_local,
           .operands = {2, 6, ast::invalid_expr, ast::invalid_expr},
           .location = location},
          {.kind = ast::StatementKind::for_, .operands = {3, 4, limit_node, 5}, .body = 1, .location = location},
          {.kind = ast::StatementKind::expression, .location = location}}},
        {1,
         {{.kind = ast::StatementKind::assign_local,
           .operands = {1, 8, ast::invalid_expr, ast::invalid_expr},
           .location = location},
          nested_assignment ? conditional : update}}};
    if (nested_assignment) body->blocks.push_back({2, {update}});
    auto recorded = body;
    recorded->callable = true;
    recorded->formals = {{ast::PassingMode::value, runes::type_of<float>(), 0, 0}};
    recorded->return_types = {runes::type_of<float>()};
    recorded->returns = {{{1}, location}};
    body->blocks[0].statements[3].kind = ast::StatementKind::return_values;
    take(ast::validate(*recorded));
    return recorded;
}
void raw_ir(Device &device) {
    const auto source = raw_versioned_source();
    const auto before = ast::dump(*source);
    const auto j = take(ad::detail::transform(source, {.mode = ad::Mode::jvp}));
    const auto v = take(ad::detail::transform(source, {.mode = ad::Mode::vjp}));
    take(ast::validate(*j.function));
    take(ast::validate(*v.function));
    check(j.report.generated_nodes == j.function->nodes.size(), "generated node report differs from emitted raw IR");
    std::size_t statements = 0;
    for (const auto &block : j.function->blocks) statements += block.statements.size();
    check(j.report.generated_statements == statements, "generated statement report differs from emitted raw IR");
    auto output = device.create_buffer<float>(4);
    Kernel1D kernel = [j = j.function, v = v.function](BufferWrite<float> output) {
        auto &builder = dsl::detail::Recorder::current();
        const auto x = def(2.f), seed = def(.5f);
        std::vector<ast::CallArgument> args{{ast::PassingMode::value, x.node(), 0},
                                            {ast::PassingMode::value, seed.node(), 0}};
        const auto first = builder.call(dsl::Function{j, std::make_shared<const dsl::FunctionBindings>()}, args),
                   second = builder.call(dsl::Function{v, std::make_shared<const dsl::FunctionBindings>()}, args);
        output.write(0u, dsl::detail::adopt_value<float>(builder, first[0]));
        output.write(1u, dsl::detail::adopt_value<float>(builder, first[1]));
        output.write(2u, dsl::detail::adopt_value<float>(builder, second[0]));
        output.write(3u, dsl::detail::adopt_value<float>(builder, second[1]));
    };
    dispatch(device, kernel, 1, output);
    check(take(output.download()) == std::vector<float>({8, 6, 8, 6}),
          "raw return expression or repeated expression epoch is wrong");
    auto invalid = std::make_shared<ast::Function>(*source);
    auto invalid_body = invalid;
    invalid_body->nodes[2].operands[0] = 99;
    const auto bad = ad::detail::transform(invalid, {.mode = ad::Mode::jvp});
    check(!bad && bad.error().code == ErrorCode::invalid_program && bad.error().location.file == "autodiff_raw_fixture",
          "malformed source diagnostic changed");
    check(ast::dump(*source) == before, "AD mutated original recorded source");
    // Ordinary raw IR permits these finite loops, but its host and MSL paths
    // differ on a mutable end expression. AD must reject the ambiguous source
    // rather than silently pick a backend's interpretation while unrolling.
    for (const auto expression : {false, true})
        for (const auto nested : {false, true}) {
            const auto ambiguous = raw_mutable_loop_bound(expression, nested);
            const auto unchanged = ast::dump(*ambiguous);
            unsupported(ad::detail::transform(ambiguous, {.mode = ad::Mode::jvp}), "mutable raw loop end", true);
            unsupported(ad::detail::transform(ambiguous, {.mode = ad::Mode::vjp}), "mutable raw loop end", true);
            check(ast::dump(*ambiguous) == unchanged, "rejected raw loop source was modified");
            const auto independent = raw_mutable_loop_bound(expression, nested, true);
            take(ad::detail::transform(independent, {.mode = ad::Mode::jvp}));
            take(ad::detail::transform(independent, {.mode = ad::Mode::vjp}));
        }
}

void malformed_operation_codes() {
    const SourceLocation location{.file = "autodiff_unknown_operation_fixture",
                                  .line = 442,
                                  .column = 5,
                                  .function = "malformed_operation_codes"};
    const auto rejected = [&](const auto &result) {
        check(!result && result.error().code == ErrorCode::invalid_program,
              "unknown operation code must fail AD validation before activity filtering");
        check(result.error().location.file == location.file && result.error().location.line == location.line,
              "unknown operation code lost its source position");
    };
    for (const auto binary : {false, true})
        for (const auto unused : {false, true}) {
            const auto original = raw_versioned_source();
            auto source = std::make_shared<ast::Function>(*original);
            auto body = source;
            ast::Expression malformed{
                .id = 4,
                .kind = binary ? ast::ExpressionKind::binary : ast::ExpressionKind::unary,
                .type = runes::type_of<float>(),
                .operands = {3, binary ? 3u : ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                .location = location};
            if (binary)
                malformed.binary = static_cast<runes::BinaryOp>(255);
            else
                malformed.unary = static_cast<runes::UnaryOp>(255);
            body->nodes.push_back(malformed);
            if (!unused) {
                body->blocks[0].statements.insert(
                    body->blocks[0].statements.begin() + 3,
                    ast::Statement{.kind = ast::StatementKind::expression,
                                   .operands = {4, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                                   .location = location});
            }
            // Both a wholly unused source node and an evaluated but passive
            // constant-only expression must be rejected before differentiation.
            const auto before = ast::dump(*source);
            rejected(ad::detail::transform(source, {.mode = ad::Mode::jvp}));
            rejected(ad::detail::transform(source, {.mode = ad::Mode::vjp}));
            check(ast::dump(*source) == before, "malformed source was modified during rejection");
        }
    for (const auto binary : {false, true}) {
        ad::detail::NormalizedFunction source;
        source.statistics.source_functions = 1;
        source.origins.push_back({location, 4, 0, ad::detail::invalid_value});
        source.values = {{runes::ScalarKind::f32, ad::detail::invalid_region, 0},
                         {runes::ScalarKind::f32, 0, 0},
                         {runes::ScalarKind::f32, 0, 0}};
        source.inputs = {0};
        source.outputs = {0};
        source.input_leaves = {{runes::type_of<float>(), 0, 1}};
        source.output_leaves = source.input_leaves;
        source.entry = 0;
        ad::detail::Evaluate constant{.result = 1, .immediate = {std::bit_cast<std::uint32_t>(1.f)}};
        ad::detail::Evaluate malformed{.result = 2,
                                       .kind = binary ? ast::ExpressionKind::binary : ast::ExpressionKind::unary,
                                       .operands = {1, binary ? 1u : ad::detail::invalid_value,
                                                    ad::detail::invalid_value, ad::detail::invalid_value}};
        if (binary)
            malformed.binary = static_cast<runes::BinaryOp>(255);
        else
            malformed.unary = static_cast<runes::UnaryOp>(255);
        source.regions.push_back({{constant, malformed}});
        rejected(ad::detail::validate_normalized(source));
        rejected(ad::detail::differentiate_and_lower(source, {.mode = ad::Mode::jvp}));
        rejected(ad::detail::differentiate_and_lower(source, {.mode = ad::Mode::vjp}));
    }
}

void generic_math(Device &device) {
    scalar_case(
        device, "acos", Callable<float(float)>{[](Float x) { return acos(x); }}, {-.75f, -.1f, .2f, .9f},
        [](double x) { return std::acos(x); }, [](double x) { return -1 / std::sqrt(1 - x * x); });
    scalar_case(
        device, "atan2", Callable<float(float)>{[](Float x) { return atan2(x, 1.f + x * x); }}, {-2.f, -.2f, .5f, 2.f},
        [](double x) { return std::atan2(x, 1 + x * x); },
        [](double x) { return (1 - x * x) / (x * x + (1 + x * x) * (1 + x * x)); });
    scalar_case(
        device, "positive-pow", Callable<float(float)>{[](Float x) { return pow(x, x + .5f); }}, {.2f, .75f, 1.5f, 3.f},
        [](double x) { return std::pow(x, x + .5); },
        [](double x) { return std::pow(x, x + .5) * (std::log(x) + (x + .5) / x); });
    scalar_case(
        device, "abs", Callable<float(float)>{[](Float x) { return runes::abs(x); }}, {-2.f, -.1f, .1f, 2.f},
        [](double x) { return std::abs(x); }, [](double x) { return x < 0 ? -1. : 1.; });
    scalar_case(
        device, "clamp", Callable<float(float)>{[](Float x) { return runes::clamp(x, .5f, 2.f); }},
        {-.1f, .75f, 1.5f, 3.f}, [](double x) { return std::clamp(x, .5, 2.); },
        [](double x) { return x > .5 && x < 2 ? 1. : 0.; });
    for (auto policy : {ad::PrimalStorage::save_all, ad::PrimalStorage::recompute_bounded}) {
        const ad::TransformOptions options{.primal_storage = policy};
        Callable<float(float, float)> lo = [](Float a, Float b) { return runes::min(a, b); };
        Callable<float(float, float)> hi = [](Float a, Float b) { return runes::max(a, b); };
        Callable<float(float)> limited = [](Float x) { return runes::clamp(x, 0.f, 1.f); };
        Callable<float(float)> absolute = [](Float x) { return runes::abs(x); };
        Callable<float(float, float)> singular = [](Float x, Float y) { return runes::max(x, sqrt(y)); };
        auto lg = take(ad::grad(lo, options)), hg = take(ad::grad(hi, options)), sg = take(ad::grad(singular, options));
        auto cg = take(ad::grad(limited, options)), ag = take(ad::grad(absolute, options));
        auto sj = take(ad::jvp(singular, options));
        auto out = device.create_buffer<float>(18);
        const std::array edge_values{
            float2{-0.f, 0.f}, float2{0.f, 1.f}, float2{2.f, 0.f},
            float2{std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min()}};
        auto edge_input = take(device.create_buffer<float2>(std::span{edge_values}));
        Kernel1D edge = [=](BufferRead<float2> inputs, BufferWrite<float> out) {
            auto z = inputs.read(0u), bounds = inputs.read(1u), singular_args = inputs.read(2u);
            auto l = lg(extract<0>(z), extract<1>(z)), h = hg(extract<1>(z), extract<0>(z));
            out.write(0u, l.template get<0>());
            out.write(1u, l.template get<1>());
            out.write(2u, h.template get<0>());
            out.write(3u, h.template get<1>());
            out.write(4u, cg(extract<0>(bounds)).template get<0>());
            out.write(5u, cg(extract<1>(bounds)).template get<0>());
            out.write(6u, ag(extract<0>(z)).template get<0>());
            out.write(7u, ag(extract<1>(z)).template get<0>());
            auto s = sg(extract<0>(singular_args), extract<1>(singular_args));
            auto j = sj(extract<0>(singular_args), extract<1>(singular_args), 1.f, 1.f);
            out.write(8u, s.template get<0>());
            out.write(9u, s.template get<1>());
            out.write(10u, j.template get<0>());
            out.write(11u, j.template get<1>());
            const auto tiny = inputs.read(3u);
            const auto tiny_min = lg(extract<0>(tiny), 0.f), tiny_max = hg(extract<1>(tiny), 0.f);
            out.write(12u, tiny_min.template get<0>());
            out.write(13u, tiny_min.template get<1>());
            out.write(14u, tiny_max.template get<0>());
            out.write(15u, tiny_max.template get<1>());
            out.write(16u, ag(extract<0>(tiny)).template get<0>());
            out.write(17u, ag(extract<1>(tiny)).template get<0>());
        };
        dispatch(device, edge, 1, edge_input, out);
        const auto values = take(out.download());
        const std::array expected{1.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f, 0.f, 1.f,
                                  0.f, 2.f, 1.f, 0.f, 1.f, 0.f, 1.f, 1.f, -1.f};
        for (unsigned i = 0; i < expected.size(); ++i) near(values[i], expected[i], 0, 0);
    }
    Callable<float(float3)> vectors = [](Float3 v) {
        return dot(normalize(cross(v, Float3{float3{1, 2, 3}})), float3{.2f, .4f, -.3f}) + length(v);
    };
    auto j = take(ad::jvp(vectors));
    auto v = take(ad::vjp(vectors));
    const std::array samples{float3{1, 0, 1}, float3{2, -1, 4}, float3{.2f, 3, -2}};
    auto input = take(device.create_buffer<float3>(std::span{samples}));
    auto out = device.create_buffer<float4>(samples.size() * 2);
    Kernel1D kernel = [=](BufferRead<float3> in, BufferWrite<float4> out) {
        auto i = dispatch_id().x;
        auto x = in.read(i);
        auto a = j(x, Float3{float3{.3f, -.2f, .1f}});
        auto b = v(x, .7f);
        auto g = b.template get<1>();
        out.write(i * 2u, make_float4(extract<0>(g), extract<1>(g), extract<2>(g), a.template get<1>()));
        out.write(i * 2u + 1u, make_float4(a.template get<0>(), b.template get<0>(), 0.f, 0.f));
    };
    dispatch(device, kernel, samples.size(), input, out);
    const auto result = take(out.download());
    const auto oracle = [](std::array<double, 3> x) {
        const std::array c{x[1] * 3 - x[2] * 2, x[2] - x[0] * 3, x[0] * 2 - x[1]};
        return (c[0] * double(.2f) + c[1] * double(.4f) - c[2] * double(.3f)) / std::hypot(c[0], c[1], c[2]) +
               std::hypot(x[0], x[1], x[2]);
    };
    for (unsigned i = 0; i < samples.size(); ++i) {
        std::array<double, 3> x{samples[i][0], samples[i][1], samples[i][2]};
        double tangent = 0, inner = 0;
        for (unsigned k = 0; k < 3; ++k) {
            auto a = x, b = x;
            a[k] += 1e-6;
            b[k] -= 1e-6;
            const auto d = (oracle(a) - oracle(b)) / 2e-6;
            near(result[i * 2][k], .7 * d);
            const auto direction = std::array{.3, -.2, .1}[k];
            tangent += d * direction;
            inner += result[i * 2][k] * direction;
        }
        near(result[i * 2][3], tangent);
        near(inner, .7 * result[i * 2][3]);
        near(result[i * 2 + 1][0], oracle(x));
        near(result[i * 2 + 1][1], oracle(x));
    }
}

void unsupported_sources(Device &device) {
    const auto reject = [](const Callable<float(float)> &source, std::string_view name, bool located = true) {
        check(!source.build_error(), std::string(name) + " fixture must be valid ordinary Callable");
        const auto original = source.dump_ast();
        unsupported(ad::jvp(source), name, located);
        unsupported(ad::vjp(source), name, located);
        check(source.dump_ast() == original, "rejected AD modified its source");
    };
    reject(Callable<float(float)>{[](Float x) { return floor(x); }}, "active floor");
    reject(Callable<float(float)>{[](Float x) { return nextafter(x, 1.f); }}, "nextafter");
    reject(Callable<float(float)>{[](Float x) { return cast<float>(cast<std::uint32_t>(x)); }},
           "float integer conversion");
    reject(Callable<float(float)>{[](Float x) { return bitcast<float>(bitcast<std::uint32_t>(x)); }}, "float bitcast");
    reject(Callable<float(float)>{[](Float x) {
               (void)dispatch_id();
               return x;
           }},
           "unused dispatch builtin");
    reject(Callable<float(float)>{[](Float x) {
               (void)subgroup_lane_id();
               return x;
           }},
           "unused subgroup builtin");
    reject(Callable<float(float)>{[](Float x) {
               threadgroup_barrier();
               return x;
           }},
           "barrier");
    reject(Callable<float(float)>{[](Float x) {
               dsl::Array<float, 2> scratch;
               (void)scratch;
               return x;
           }},
           "unused private allocation", false);
    reject(Callable<float(float)>{[](Float x) {
               ThreadgroupArray<float, 2> scratch;
               (void)scratch;
               return x;
           }},
           "unused shared allocation", false);
    reject(Callable<float(float)>{[](Float x) {
               tile::Builder tiles{dsl::detail::Recorder::current(), 4};
               (void)tiles.splat(x.node(), {4});
               return x;
           }},
           "symbolic Tile storage", false);
    reject(Callable<float(float)>{[](Float x) {
               Var<float> y = x;
               while_([&] { return y.load() < 2.f; }, [&] { y.store(y.load() + 1.f); });
               return y.load();
           }},
           "dynamic while");
    reject(Callable<float(float)>{[](Float x) {
               for_(2u, [&](UInt) { if_(x > 0.f, [&] { break_(); }); });
               return x;
           }},
           "break");
    reject(Callable<float(float)>{[](Float x) {
               for_(2u, [&](UInt) { continue_(); });
               return x;
           }},
           "continue");
    reject(Callable<float(float)>{[](Float x) {
               if_(x > 0.f, [&] { return_(x * x); });
               return x;
           }},
           "early return");
    // The ordinary validator requires the step node itself to be a positive
    // constant. Factories must preserve its earlier zero-step error.
    for (const auto end : {0u, 2u}) {
        Callable<float(float)> invalid = [end](Float x) {
            for_(0u, end, 0u, [&](UInt) {});
            return x;
        };
        check(invalid.build_error().has_value(), "literal zero step lost ordinary validation");
        const auto forward = ad::jvp(invalid);
        const auto reverse = ad::vjp(invalid);
        for (const auto *error : {forward ? nullptr : &forward.error(), reverse ? nullptr : &reverse.error()})
            check(error && error->code == invalid.build_error()->code &&
                      error->message == invalid.build_error()->message &&
                      error->location.file == invalid.build_error()->location.file &&
                      error->location.line == invalid.build_error()->location.line,
                  "AD did not preserve literal zero-step recording error");
    }
    reject(Callable<float(float)>{[](Float x) {
               for_(0xfffffffeu, 0xffffffffu, 2u, [&](UInt) {});
               return x;
           }},
           "final increment wrap");
    auto buffer = device.create_buffer<float>(1);
    Callable<float(float)> captured = [buffer](Float x) {
        if_(def(false), [&] { (void)buffer->read(0u); });
        return x;
    };
    reject(captured, "dead captured read", false);
    reject(Callable<float(float)>{[captured](Float x) { return captured(x); }}, "transitive capture", false);
    auto counter = device.create_buffer<std::uint32_t>(1);
    reject(Callable<float(float)>{[counter](Float x) {
               if_(def(false), [&] { (void)counter->atomic_fetch_add(0u, 1u); });
               return x;
           }},
           "dead captured atomic", false);
    Callable<void(float &)> reference = [](Var<float> &x) { x.store(x.load() + 1.f); };
    reject(Callable<float(float)>{[reference](Float x) {
               Var<float> v = x;
               reference(v);
               return v.load();
           }},
           "reference helper", false);
    Callable<float(float)> square = [](Float x) { return x * x; };
    const auto differentiated = take(ad::grad(square));
    reject(Callable<float(float)>{[differentiated](Float x) { return differentiated(x).template get<0>(); }},
           "nested derivative provenance", false);
    const auto tangent = take(ad::jvp(square));
    reject(Callable<float(float)>{[tangent](Float x) {
               if_(def(false), [&] { (void)tangent(x, 1.f); });
               return x;
           }},
           "dead nested derivative provenance", false);
}

void reverse_first_contribution(Device &device) {
    Callable<float(float)> identity = [](Float x) { return x; };
    Callable<float(float, float)> joined = [](Float x, Float selector) {
        const auto base = x * 2.f;
        Var<float> result = base;
        if_(selector > 0.f, [&] { result.store(base + x); });
        return result.load();
    };
    const auto id = take(ad::vjp(identity));
    const auto branch = take(ad::vjp(joined));
    const std::vector<float> seeds{-0.f, -.75f, -0.f, -.75f};
    auto input = take(device.create_buffer<float>(std::span<const float>{seeds}));
    auto output = device.create_buffer<float>(20);
    Kernel1D kernel = [id, branch](BufferRead<float> input, BufferWrite<float> output) {
        const auto i = dispatch_id().x;
        Var<float> selector = -1.f;
        if_(i < 2u, [&] { selector.store(1.f); });
        const auto a = id(2.f, input.read(i));
        const auto b = branch(2.f, selector.load(), input.read(i));
        output.write(i * 5u, a.template get<0>());
        output.write(i * 5u + 1u, a.template get<1>());
        output.write(i * 5u + 2u, b.template get<0>());
        output.write(i * 5u + 3u, b.template get<1>());
        output.write(i * 5u + 4u, b.template get<2>());
    };
    dispatch(device, kernel, 4, input, output);
    const auto values = take(output.download());
    for (std::size_t i = 0; i != seeds.size(); ++i) {
        const auto factor = i < 2 ? 3.f : 2.f;
        near(values[i * 5], 2);
        near(values[i * 5 + 2], 2 * factor);
        check(std::bit_cast<std::uint32_t>(values[i * 5 + 1]) == std::bit_cast<std::uint32_t>(seeds[i]),
              "identity VJP changed the first seed contribution bits");
        near(values[i * 5 + 3], factor * seeds[i]);
        near(values[i * 5 + 4], 0);
        if ((i % 2) == 0)
            check(std::bit_cast<std::uint32_t>(values[i * 5 + 3]) == 0x80000000u,
                  "conditional reverse contribution lost negative zero at the branch join");
    }
}

void tuple_helper(Device &device) {
    Callable<Struct<float, float>(float)> parts = [](Float x) { return make_struct(x * x, x + 1.f); };
    Callable<float(float)> combined = [parts](Float x) {
        auto result = parts(x);
        return result.get<0>() + result.get<1>();
    };
    scalar_case(
        device, "tuple helper", combined, {-2.f, -.5f, 1.f, 3.f}, [](double x) { return x * x + x + 1; },
        [](double x) { return 2 * x + 1; });
}

void limits_and_context(Device &device) {
    Callable<float(float)> square = [](Float x) { return x * x; };
    const std::array members{&ad::TransformOptions::max_source_nodes, &ad::TransformOptions::max_generated_nodes,
                             &ad::TransformOptions::max_generated_statements,
                             &ad::TransformOptions::max_normalized_values, &ad::TransformOptions::max_saved_bytes};
    for (const auto member : members) {
        ad::TransformOptions options;
        options.*member = 0;
        unsupported(ad::vjp(square, options), "zero transformation budget");
    }
    Callable<float(float)> parent = [square](Float x) { return square(x); };
    unsupported(ad::jvp(parent, {.max_call_depth = 0}), "call depth budget");
    Callable<float(float)> empty;
    const auto empty_result = ad::jvp(empty);
    check(!empty_result && empty_result.error().code == ErrorCode::invalid_program,
          "empty Callable must fail without dereferencing null IR");
    Callable<float(float)> invalid = [](Float) -> Float {
        throw std::runtime_error("intentional source recording failure");
    };
    check(invalid.build_error().has_value(), "invalid source fixture lost build error");
    const auto invalid_result = ad::vjp(invalid);
    check(!invalid_result && invalid_result.error().message == invalid.build_error()->message,
          "AD did not preserve source recording failure");
    bool active_rejected = false;
    Kernel1D context = [&](BufferWrite<float> output) {
        const auto transformed = ad::jvp(square);
        active_rejected = !transformed;
        output.write(0u, square(3.f));
    };
    check(active_rejected && !context.build_error(),
          "transform corrupted or silently entered active recording context");
    auto output = device.create_buffer<float>(3);
    dispatch(device, context, 1, output);
    near(take(output.download_at(0)), 9);
    const auto transformed = take(ad::jvp(square));
    std::source_location call_site;
    Kernel1D located = [&](BufferWrite<float> out) {
        call_site = std::source_location::current();
        const auto value = transformed.call_at(call_site, 2.f, 1.f);
        out.write(0u, value.template get<1>());
    };
    check(!located.build_error() && located.ast_function().calls.size() == 1, "wrapper call_at failed recording");
    check(located.ast_function().calls[0].location.file == call_site.file_name() &&
              located.ast_function().calls[0].location.line == call_site.line(),
          "derivative wrapper lost call_at location");
    std::optional<Float> foreign;
    Kernel1D first = [&] { foreign.emplace(def(2.f)); };
    Kernel1D misuse = [&] { (void)transformed(*foreign, 1.f); };
    check(!first.build_error() && misuse.build_error().has_value(),
          "derivative wrapper accepted foreign recording value");
    auto pipeline = [&] {
        Callable<float()> constant = [] { return def(7.f); };
        const auto j = take(ad::jvp(constant));
        const auto v = take(ad::vjp(constant));
        const auto g = take(ad::grad(constant));
        Kernel1D kernel = [j, v, g](BufferWrite<float> out) {
            const auto forward = j();
            const auto reverse = v(3.f);
            (void)g();
            out.write(0u, forward.template get<0>());
            out.write(1u, forward.template get<1>());
            out.write(2u, reverse.template get<0>());
        };
        return take(device.compile(kernel, {.fast_math = false}));
    }();
    CommandEncoder encoder;
    take(encoder.dispatch(pipeline(output), 1u));
    take(take(device.submit(std::move(encoder))).wait());
    check(take(output.download()) == std::vector<float>({7, 0, 7}),
          "zero-argument derivative or retained wrapper lifetime failed");
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = runes::tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        std::cout << "autodiff device=" << device->name() << '\n';
        elementary_and_storage(*device);
        branches_and_loops(*device);
        unselected_branch_merge(*device);
        vectors(*device);
        raw_ir(*device);
        masked_shift_loop_bounds(*device);
        malformed_operation_codes();
        generic_math(*device);
        unsupported_sources(*device);
        reverse_first_contribution(*device);
        primal_storage_policy(*device);
        tuple_helper(*device);
        limits_and_context(*device);
        std::cout << "autodiff tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
