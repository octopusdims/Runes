#include "../common/backend_device.hpp"
#include "../common/recording.hpp"
#include <runes/math.hpp>
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#include <array>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

using namespace runes;

struct Pixel {
    float3 color{};
    float alpha{1.f};
};
RUNES_STRUCT(Pixel, color, alpha);

namespace {
template <class T> concept CanDef = requires(T &v) { def(v); };
template <class T> concept CanCopy = requires(T &v) { snapshot(v); clone(v); };
template <class B, class I, class F> concept CanReadOr = requires(B &b, I &i, F &f) { b.read_or(i, f); };
template <class I> concept CanLoop = requires(I &i) { for_(i, [](UInt) {}); };
template <class X, class Y> concept CanCompare = requires(X &x, Y &y) { x < y; };
template <class T> concept CanBranch = requires(Bool condition, T (*f)()) {
    if_value(condition, f, [] { return 0.f; });
};
template <class V, std::size_t... I> concept CanSet = requires(V &v, Float2 xy) { v.template set_swizzle<I...>(xy); };
using ReadRef = decltype(std::declval<BufferRead<Pixel>>()[0]);
using WriteRef = decltype(std::declval<BufferWrite<Pixel>>()[0]);
static_assert(CanDef<float> && CanDef<Pixel> && !CanDef<Float> && !CanDef<Var<float>> && !CanDef<ReadRef>);
static_assert(CanCopy<Float> && CanCopy<Var<Pixel>> && CanCopy<ReadRef> && !CanCopy<WriteRef> && !CanCopy<float>);
static_assert(std::same_as<decltype(snapshot(std::declval<Var<float3> &>().x)), Float>);
static_assert(std::same_as<decltype(clone(std::declval<ReadRef>().color)), Var<float3>>);
static_assert(CanReadOr<BufferRead<float>, UInt, float> && CanReadOr<BufferReadWrite<float>, int, Var<float>>);
static_assert(!CanReadOr<BufferWrite<float>, UInt, float> && !CanReadOr<BufferRead<float>, UInt, UInt>);
static_assert(!CanReadOr<BufferRead<float>, Int, float> && !CanReadOr<BufferRead<float>, float, float>);
static_assert(CanLoop<unsigned long long> && CanLoop<Var<unsigned>> && !CanLoop<bool> && !CanLoop<float> && !CanLoop<Int>);
static_assert(CanBranch<Float> && CanBranch<float> && !CanBranch<void> && !CanBranch<unsigned> && !CanBranch<Float &>);
static_assert(!CanBranch<Var<float>> && !CanBranch<ReadRef> && !CanBranch<BufferRead<float>>);
static_assert(CanSet<Var<float3>, 1, 0> && !CanSet<Var<float3>, 0, 0> && !CanSet<Var<float3>, 1, 3>);
static_assert(!CanSet<Float3, 0, 1> && !CanSet<Var<uint2>, 0, 1> && !CanSet<Var<float3>, 0, 1, 2>);
static_assert(!CanCompare<Float2, Float3> && !CanCompare<Float3, UInt> && !CanCompare<Float3, double>);
static_assert(!CanCompare<Bool2, Bool2> && !CanCompare<Value<float2x2>, Value<float2x2>>);
static_assert(std::same_as<decltype(0.f < std::declval<Float3>()), Bool3>);
static_assert(std::same_as<decltype(std::declval<Var<uint2>>() >= 0u), Bool2>);
static_assert(std::same_as<decltype(std::declval<Bool4>() == true), Bool4>);
static_assert(std::same_as<decltype(std::declval<Int2>() != std::declval<int2>()), Bool2>);

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    if constexpr (!std::same_as<T, void>) return std::move(*result);
}
template <class K> void validate(const K &kernel) {
    if (kernel.build_error()) throw std::runtime_error(kernel.build_error()->describe());
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(tests::executable(kernel)));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(tests::executable(kernel)));
#endif
}
template <class K, class... Args>
void run(Device &device, const K &kernel, bool optimize, unsigned count, Args &&...args) {
    auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
    CommandEncoder commands;
    require(commands.dispatch(shader(std::forward<Args>(args)...), count));
    require(require(device.submit(std::move(commands))).wait());
}

void diagnostics() {
    unsigned line{};
    const auto check_error = [&](const auto &kernel, ErrorCode code) {
        const auto &e = kernel.build_error();
        if (!e || e->code != code || e->location.line != line ||
            e->location.file.find("shader_expressions_tests.cpp") == std::string::npos)
            throw std::runtime_error("expected diagnostic on line " + std::to_string(line) + ", got " +
                                     (e ? e->describe() : "no error"));
    };
    Kernel1D negative = [&] {
        line = __LINE__ + 1;
        for_(-1, 2u, [](UInt) {});
    };
    check_error(negative, ErrorCode::invalid_control_flow);
    Kernel1D overflow = [&] {
        line = __LINE__ + 1;
        for_(0u, 3u, 1ull << 32u, [](UInt) {});
    };
    check_error(overflow, ErrorCode::invalid_control_flow);
    Kernel1D invalid = [&](BufferRead<float> input) {
        line = __LINE__ + 1;
        (void)input.read_or(-1, 0.f);
    };
    check_error(invalid, ErrorCode::invalid_binding);
    Kernel1D wide = [&](BufferRead<float> input) {
        line = __LINE__ + 1;
        (void)input[1ull << 32u];
    };
    check_error(wide, ErrorCode::invalid_binding);
    Kernel1D unbound = [&] {
        line = __LINE__ + 1;
        (void)Buffer<float>{}->read_or(0, 0.f);
    };
    check_error(unbound, ErrorCode::invalid_binding);
    std::optional<Var<float3>> escaped;
    Kernel1D owner = [&] { escaped.emplace(float3{}); };
    Kernel1D foreign = [&] {
        line = __LINE__ + 1;
        (void)snapshot(escaped->x);
    };
    check_error(foreign, ErrorCode::invalid_program);
}

void branches(Device &device) {
    const std::array values{2.f, 5.f};
    auto input = require(device.create_buffer<float>(values));
    auto constants = require(device.create_immutable_buffer<float>(values));
    auto empty = device.create_buffer<float>(0u);
    unsigned yes{}, no{};
    Kernel1D kernel = [&](BufferRead<float> data, BufferReadWrite<unsigned> counts, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto guarded = if_value(i < data.size(), [&] {
            ++yes;
            (void)counts.atomic_fetch_add(i, 1u);
            return data.read(i);
        }, [&] {
            ++no;
            (void)counts.atomic_fetch_add(i, 10u);
            return -1.f;
        });
        Var index = i;
        const auto v = data.read_or(index, -1.f);
        index += 2u;
        const auto pixel = if_value(i < data.size(), [&] { return Value<Pixel>{Float3{v}}; },
                                    [] { return Pixel{{-1.f, 0.f, 0.f}}; });
        const auto basis = if_value(i == 0u, [] { return identity_matrix<2>(); }, [] { return Value<float2x2>{}; });
        out.write(2u * i, make_float4(guarded, pixel.color.x, input->read_or(i, -1.f), constants->read_or(i, -1.f)));
        out.write(2u * i + 1u, make_float4(empty->read_or(i, 7.f), data.read_or(0xffffffffu, 9.f),
                                          cast<float>(counts.read_or(i, 100u)), dsl::extract<0>(basis).x));
    };
    validate(kernel);
    check(yes == 1 && no == 1, "each branch must record exactly once");
    for (bool optimize : {false, true}) {
        auto out = device.create_buffer<float4>(6);
        auto counts = device.create_buffer<unsigned>(3);
        run(device, kernel, optimize, 3, input, counts, out);
        const auto rows = require(out.download());
        for (unsigned i = 0; i < 3; ++i) {
            const float f = i < 2 ? values[i] : -1.f;
            check(rows[2 * i] == float4{f, f, f, f}, "guarded read or record branch changed");
            check(rows[2 * i + 1] == float4{7.f, 9.f, i < 2 ? 1.f : 10.f, i ? 0.f : 1.f},
                  "unselected effect executed, empty buffer read, or matrix branch changed");
        }
    }
}

void snapshots(Device &device) {
    const std::array values{Pixel{{1.f, 2.f, 3.f}}};
    auto input = require(device.create_buffer<Pixel>(values));
    Kernel1D kernel = [input](BufferWrite<float4> out) {
        const auto original = snapshot(input->at(0));
        auto color = clone(input->at(0).color);
        const auto red = snapshot(color.r);
        auto copy = clone(std::move(color));
        color.set_swizzle<0, 1>(color.yx());
        copy.set_swizzle<2, 0>(float2{7.f, 8.f});
        auto local = clone(original);
        const auto saved = snapshot(local.color);
        local.color.set_swizzle<2, 0, 1>(local.color);
        out.write(0u, make_float4(color, red));
        out.write(1u, make_float4(copy, original.alpha));
        out.write(2u, make_float4(local.color, saved.x));
    };
    validate(kernel);
    unsigned reads{};
    for (const auto &n : kernel.ast_function().nodes) reads += n.kind == ast::ExpressionKind::buffer_read;
    check(reads == 2, "snapshot and clone must each read storage once");
    for (bool optimize : {false, true}) {
        auto out = device.create_buffer<float4>(3);
        run(device, kernel, optimize, 1, out);
        const auto rows = require(out.download());
        check(rows[0] == float4{2, 1, 3, 1} && rows[1] == float4{8, 2, 7, 1} && rows[2] == float4{2, 3, 1, 1},
              "swizzle aliasing, mutable copy, or snapshot changed");
    }
}

void graphics_math(Device &device) {
    constexpr float3 value{-.5f, .25f, 1.5f}, normal{0, 1, 0}, down{0, -1, 0}, side{1, 0, 0};
    static_assert(saturate(value) == float3{0, .25f, 1});
    static_assert(smoothstep(0.f, 1.f, value) == float3{0, .15625f, 1});
    static_assert(lerp(0.f, 2.f, value) == float3{-1, .5f, 3});
    static_assert(step(.25f, value) == float3{0, 1, 1});
    static_assert(reflect(down, normal) == normal);
    static_assert(min_component(value) == -.5f && max_component(value) == 1.5f);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        Var v = value;
        const auto mask = v < 1.f;
        const auto inside = all(all(v >= value), all(v <= value));
        out.write(0u, make_float4(lerp(0.f, 2.f, v), min_component(v)));
        out.write(1u, make_float4(saturate(v), max_component(v)));
        out.write(2u, make_float4(step(.25f, v), cast<float>(inside)));
        out.write(3u, make_float4(smoothstep(0.f, 1.f, v), smoothstep(.25f, .25f, v.y)));
        out.write(4u, make_float4(reflect(Float3{down}, normal), cast<float>(any(1.f < v))));
        out.write(5u, make_float4(refract(Float3{down}, normal, .5f), cast<float>(none(v != value))));
        v = float3{};
        out.write(6u, make_float4(refract(Float3{side}, normal, 2.f), cast<float>(all(mask == bool3{true,true,false}))));
    };
    validate(kernel);
    for (bool optimize : {false, true}) {
        auto out = device.create_buffer<float4>(7);
        run(device, kernel, optimize, 1, out);
        const auto rows = require(out.download());
        const std::array reference{lerp(0.f, 2.f, value), saturate(value), step(.25f, value),
                                   smoothstep(0.f, 1.f, value), reflect(down, normal), refract(down, normal, .5f),
                                   refract(side, normal, 2.f)};
        for (unsigned i = 0; i < rows.size(); ++i) {
            check(float3{rows[i][0], rows[i][1], rows[i][2]} == reference[i], "host and DSL math differ");
            check(rows[i].w() == (i == 0 ? -.5f : i == 1 ? 1.5f : 1.f), "comparison, mask snapshot or reduction differs");
        }
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        diagnostics();
        auto selected = tests::create_device(argc > 1 ? argv[1] : "");
        if (!selected && selected.error().code == ErrorCode::backend_unavailable) return 77;
        auto device = require(std::move(selected));
        branches(device);
        snapshots(device);
        graphics_math(device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
