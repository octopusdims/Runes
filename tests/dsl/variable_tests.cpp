#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#include <runes/math.hpp>
#include <array>
#include <bit>
#include <iostream>
#include <optional>
#include <limits>

using namespace runes;
using namespace runes::dsl;

struct Pair {
    float x{}, y{};
};
RUNES_STRUCT(Pair, x, y);
struct State {
    Pair pair{};
    std::array<float, 2> history{};
    unsigned count{3u};
};
RUNES_STRUCT(State, pair, history, count);
struct Vectors {
    std::array<float4, 2> colors{};
};
RUNES_STRUCT(Vectors, colors);

static_assert(!std::is_copy_constructible_v<Var<Pair>>);
static_assert(!std::is_copy_assignable_v<Value<Pair>>);
static_assert(std::is_assignable_v<Var<Pair> &, const Var<Pair> &>);
static_assert(std::is_assignable_v<Var<Pair> &, Var<Pair> &&>);
static_assert(!std::is_assignable_v<const Var<Pair> &, Pair>);
static_assert(!std::is_assignable_v<Var<float> &, Var<unsigned> &>);
static_assert(std::is_convertible_v<const Var<Pair> &, Value<Pair>>);
static_assert(!std::is_convertible_v<Var<bool>, bool>);

template <typename L, typename R>
concept AddAssignable = requires(L &&lhs, R &&rhs) { lhs += rhs; };
template <typename L, typename R>
concept DivideAssignable = requires(L &&lhs, R &&rhs) { lhs /= rhs; };
template <typename L, typename R>
concept ShiftAssignable = requires(L &&lhs, R &&rhs) { lhs <<= rhs; };
static_assert(AddAssignable<Var<float> &, float>);
static_assert(AddAssignable<Var<float3> &, Value<float3>>);
static_assert(!AddAssignable<Value<float> &, float>);
static_assert(!AddAssignable<const Var<float> &, float>);
static_assert(!AddAssignable<Var<bool> &, bool>);
static_assert(!AddAssignable<Var<Pair> &, Pair>);
static_assert(!AddAssignable<Var<float> &, Var<unsigned> &>);
static_assert(!DivideAssignable<Var<float2x2> &, float2x2>);
static_assert(!ShiftAssignable<Var<int> &, int>);
static_assert(std::same_as<decltype(std::declval<Var<float> &>() += 1.f), Var<float> &>);
static_assert(std::same_as<decltype(std::declval<Var<float>>() += 1.f), Var<float>>);
static_assert(requires(Var<State> &state) { state.history[0] += 1.f; });
template <typename T, typename V>
concept PrivateWritable = requires(PrivateArray<T> &array, V &&value) { array.write(0u, value); };
static_assert(PrivateWritable<State, Var<State> &>);
static_assert(!PrivateWritable<State, Var<Pair> &>);
static_assert(!PrivateWritable<float, Value<unsigned>>);

namespace {
void check(bool valid, const char *message) {
    if (!valid) throw std::runtime_error(message);
}
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
}
template <class T> concept HasZ = requires(T v) { v.z; };
static_assert(!HasZ<UInt2> && HasZ<Float3>);
static_assert(!std::is_assignable_v<decltype((std::declval<Float4 &>().x)), Float>);
static_assert(std::same_as<decltype(std::declval<UInt2>().x), UInt>);

template <class T> concept CanWriteXY = requires(T &v) { v.xy() = float2{}; };
static_assert(!HasZ<Var<uint2>> && HasZ<Var<float3>>);
static_assert(!CanWriteXY<Var<float4>>);
using ColorArray = std::array<float4, 2>;
static_assert(std::same_as<decltype(std::declval<const Var<ColorArray> &>()[0]), Float4>);
static_assert(std::same_as<decltype(std::declval<Var<ColorArray> &&>()[0]), Var<float4>>);
static_assert(std::same_as<decltype(field<&Vectors::colors>(std::declval<const Var<Vectors> &>())), Value<ColorArray>>);
static_assert(std::same_as<decltype(field<&Vectors::colors>(std::declval<Var<Vectors> &&>())), Var<ColorArray>>);
template <class T> concept CanWriteNestedLane = requires(T &v) { field<&Vectors::colors>(v)[0].x = 1.f; };
static_assert(CanWriteNestedLane<Var<Vectors>> && !CanWriteNestedLane<const Var<Vectors>>);
static_assert(!std::is_assignable_v<decltype((std::declval<const Var<float3> &>().x)), Float>);
static_assert(!AddAssignable<decltype((std::declval<const Var<float3> &>().x)), float>);
static_assert(std::is_assignable_v<decltype((std::declval<Var<float3> &>().z)), Float>);
static_assert(!std::is_assignable_v<decltype((std::declval<Var<float3> &>().z)), UInt>);

void mutable_components(Device &device) {
    Kernel1D unused = [] {
        Var v = Float3{1.f};
        Var moved = std::move(v);
    };
    check(!unused.build_error(), "moving vector failed");
    for (const auto &n : unused.ast_function().nodes)
        check(n.kind != ast::ExpressionKind::extract, "unused mutable lanes eagerly extracted");
    Kernel1D moved = [] {
        Var v = Float3{1.f};
        Var owner = std::move(v);
        v.y = 42.f;
    };
    check(moved.build_error().has_value(), "moved-from vector component accepted a write");
    Kernel1D copied = [] {
        Var v = Float3{1.f};
        auto old_x = v.x;
        old_x += 42.f;
    };
    check(copied.build_error().has_value(), "copied component wrote through to its source");
    std::optional<Var<float3>> escaped;
    {
        Kernel1D owner = [&] { escaped.emplace(float3{}); };
        check(!owner.build_error(), "vector owner failed recording");
        Kernel1D foreign = [&] { escaped->z = 2.f; };
        check(foreign.build_error().has_value(), "foreign vector component write accepted");
    }
    Kernel1D expired = [&] { const auto saved = escaped->x; };
    check(expired.build_error().has_value(), "expired vector component accepted a snapshot");

    Callable<float(float4 &)> advance = [](Var<float4> &v) -> Float {
        v.y = 7.f;
        v.x *= 2.f;
        return v.z;
    };
    Callable<float(float)> twice = [](Float x) { return x + x; };
    Kernel1D kernel = [advance, twice](BufferWrite<float4> out) {
        Var offsets = UInt2{dispatch_id().x};
        offsets.x *= 4u;
        Var<Vectors> state;
        state.colors[0] = float4{1, 2, 3, 4};
        const auto saved = state.colors[0].x;
        auto first = state.colors[0];
        Var copy = first.x;
        const Float old_y = first.y;
        const auto old_rgb = first.zyx();
        first.r = first.g;
        first.x += first.x;
        first.b = -first.z;
        first.a = twice(first.b);
        copy += 2.f;
        out.write(offsets.x, make_float4(saved, old_y, copy, old_rgb.x));
        out.write(offsets.x + 1u, first);

        // The right operand modifies two lanes before the compound read.
        first.x += advance(first);
        state.colors[0].y = 9.f;
        auto owner = std::move(first);
        owner.z = owner.y;
        out.write(offsets.x + 2u, owner);

        Var second = Float4{owner.x};
        const auto previous = second.swizzle<0, 0>();
        if_else(offsets.y == 0u, [&] { second.x = 23.f; }, [&] { second.x = 29.f; });
        const auto temporary = Var{Float3{7.f}}.z;
        out.write(offsets.x + 3u, make_float4(second.x, previous.y, temporary, second.r));
    };
    if (kernel.build_error()) throw std::runtime_error(kernel.build_error()->describe());
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
    for (bool optimize : {false, true}) {
        auto out = device.create_buffer<float4>(8u);
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(out), 2u));
        require(require(device.submit(std::move(commands))).wait());
        const auto result = require(out.download());
        for (unsigned i = 0; i < 2; ++i) {
            const auto branch = i ? 29.f : 23.f;
            check(result[i * 4] == float4{1, 2, 3, 3}, "copied lane or swizzle lost its snapshot");
            check(result[i * 4 + 1] == float4{4, 2, -3, -6}, "compound component update changed another lane");
            check(result[i * 4 + 2] == float4{5, 9, 9, -6}, "nested vector write lost an aliased update");
            check(result[i * 4 + 3] == float4{branch, 5, 7, branch}, "lane projection reused a stale definition");
        }
    }
}

void components(Device &device) {
    std::optional<Float> escaped;
    Kernel1D unused = [&] { escaped.emplace(Float3{float3{}}.z); };
    check(!unused.build_error(), "unused component could not be recorded");
    for (const auto &n : unused.ast_function().nodes)
        check(n.kind != ast::ExpressionKind::extract, "unused vector eagerly extracted a component");
    Kernel1D expired = [&] { (void)(*escaped + 1.f); };
    check(expired.build_error().has_value(), "component escaped its recording");
    Callable<float(float)> twice = [](Float v) { return v + v; };
    Kernel1D project = [twice](BufferWrite<float4> output) {
        Var<float3> mutable_value{float3{1, 2, 3}};
        const auto saved = mutable_value.load().zyx();
        const auto x = saved.r, y = saved.y;
        mutable_value.store(float3{});
        const auto index = dispatch_id().xy().x;
        if_else(index == 0u, [&] { output.write(index, make_float4(twice(x), y, saved.b, -x)); },
                [&] { output.write(index, make_float4(x, y, saved.rgb().z, saved.swizzle<0,0>().y)); });
    };
    auto out = device.create_buffer<float4>(2);
    auto shader = require(device.compile(project));
    CommandEncoder commands;
    require(commands.dispatch(shader(out), 2u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(out.download()) == std::vector<float4>{{6,2,1,-3}, {3,2,1,3}}, "invalid lazy projection");
}

void lifetime() {
    std::optional<Var<State>> escaped;
    {
        Kernel1D owner = [&] { escaped.emplace(State{}); };
        check(!owner.build_error(), "owner failed recording");
        Kernel1D foreign_read = [&] { const Value snapshot{*escaped}; };
        Kernel1D foreign_write = [&] { escaped->pair.x = 7.f; };
        Kernel1D foreign_update = [&] { escaped->pair.x += 7.f; };
        Kernel1D foreign_copy = [&] {
            Var<State> local;
            local = *escaped;
        };
        check(foreign_read.build_error() && foreign_write.build_error() && foreign_update.build_error() &&
                  foreign_copy.build_error(),
              "natural syntax bypassed foreign recording-context checks");
    }
    Kernel1D expired = [&] { (void)snapshot(escaped->pair); };
    check(expired.build_error().has_value(), "expired context accepted a field snapshot");
    Kernel1D moved = [] {
        Var<Pair> source{1.f, 2.f};
        auto owner = std::move(source);
        source = Pair{};
    };
    check(moved.build_error().has_value(), "assignment revived a moved-from position");
}

void compound_assignment(Device &device) {
    Callable<float(float &)> advance = [](Var<float> &value) -> Float {
        value += 1.f;
        return value;
    };
    Kernel1D kernel = [advance](BufferRead<float> input, BufferWrite<float4> output) {
        const UInt index = dispatch_id().x;
        Var<State> state{Value<Pair>{input.read(index), 3.f}};
        const Value before{state};
        auto &same_position = (state.pair.x += state.pair.y);
        same_position *= 2.f;
        state.pair.y *= state.pair.y;
        auto history = (state.history[0] += 7.f);
        history -= 2.f; // The returned array-element handle outlives the expression.
        state.history[1] += state.history[0] * 2.f;
        state.pair.x += advance(state.pair.x);
        PrivateArray<State> copies{1u};
        copies.write(0u, state);
        state.pair.x = 0.f;
        const auto saved = copies.read(0u);
        output.write(index * 5u, make_float4(saved.pair.x, saved.pair.y, saved.history[0], saved.history[1]));

        Var<unsigned> bits{5u};
        bits += 3u;
        bits -= 1u;
        bits *= 3u;
        bits /= 2u;
        bits %= 7u;
        bits &= 6u;
        bits |= 8u;
        bits ^= 3u;
        bits <<= 33u;
        bits >>= 1u;
        Var<int> signed_value{-10};
        signed_value /= 3;
        signed_value %= 2;
        signed_value *= -2;
        Var<bool> flag{true};
        flag &= false;
        flag |= true;
        output.write(index * 5u + 1u,
                     make_float4(cast<float>(bits), cast<float>(signed_value), cast<float>(flag), before.pair.x));

        Var<float3> vector{float3{1.f, 2.f, 4.f}};
        vector += float3{2.f, 3.f, 4.f};
        vector *= vector;
        vector /= float3{3.f, 5.f, 8.f};
        vector -= float3{1.f, 2.f, 4.f};
        Var<unsigned> visits{0u};
        while_([&] { return state.count > 0u; },
               [&] {
                   state.count -= 1u;
                   visits += 2u;
               });
        output.write(index * 5u + 2u,
                     make_float4(extract<0>(vector), extract<1>(vector), extract<2>(vector), cast<float>(visits)));
        Var<float2x2> matrix{matrix_from_rows<2>({1.f, 2.f, 3.f, 4.f})};
        matrix += identity_matrix<2>();
        matrix *= identity_matrix<2>();
        matrix -= identity_matrix<2>();
        output.write(index * 5u + 3u, make_float4(extract<0>(extract<0>(matrix)), extract<1>(extract<0>(matrix)),
                                                  extract<0>(extract<1>(matrix)), extract<1>(extract<1>(matrix))));
        output.write(index * 5u + 4u,
                     make_float4(before.pair.x, before.pair.y, cast<float>(before.count), cast<float>(state.count)));
    };
    if (kernel.build_error()) throw std::runtime_error(kernel.build_error()->describe());
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
    const std::array values{2.f, -3.f, .5f};
    auto input = require(device.create_buffer<float>(values));
    for (bool optimize : {false, true}) {
        auto output = device.create_buffer<float4>(values.size() * 5u);
        const auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(input, output), unsigned(values.size())));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(output.download());
        for (unsigned i = 0; i < values.size(); ++i) {
            check(actual[i * 5u] == float4{4.f * (values[i] + 3.f) + 2.f, 9.f, 5.f, 10.f},
                  "compound field update lost aliasing, position identity or call side effects");
            if (actual[i * 5u + 1u] != float4{9.f, 2.f, 1.f, values[i]}) {
                const auto &row = actual[i * 5u + 1u];
                throw std::runtime_error("compound integer/bool update changed, optimize=" + std::to_string(optimize) +
                                         " row=" + std::to_string(i) + " values=" + std::to_string(row[0]) + "," +
                                         std::to_string(row[1]) + "," + std::to_string(row[2]) + "," +
                                         std::to_string(row[3]));
            }
            check(actual[i * 5u + 2u] == float4{2.f, 3.f, 4.f, 6.f}, "compound vector or loop update changed");
            check(actual[i * 5u + 3u] == float4{1.f, 3.f, 2.f, 4.f}, "compound matrix update changed");
            check(actual[i * 5u + 4u] == float4{values[i], 3.f, 3.f, 0.f}, "compound update changed a snapshot");
        }
    }
}

void signed_remainder(Device &device) {
    const std::array input{int2{-10, 3},
                           int2{10, -3},
                           int2{-10, -3},
                           int2{10, 3},
                           int2{-3, 2},
                           int2{3, -2},
                           int2{std::numeric_limits<int>::min(), 3},
                           int2{std::numeric_limits<int>::min(), -3},
                           int2{3, std::numeric_limits<int>::min()},
                           int2{-3, std::numeric_limits<int>::min()},
                           int2{std::numeric_limits<int>::min(), std::numeric_limits<int>::min()}};
    Kernel1D kernel = [](BufferRead<int2> pairs, BufferWrite<int2> output) {
        const auto index = dispatch_id().x;
        const auto pair = pairs.read(index);
        const auto left = extract<0>(pair), right = extract<1>(pair);
        Var<int> remainder = left;
        remainder %= right;
        output.write(index, runes::dsl::detail::make_vector<int, 2>(left % right, remainder));
    };
    if (kernel.build_error()) throw std::runtime_error(kernel.build_error()->describe());
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
    auto pairs = require(device.create_buffer<int2>(input));
    for (bool optimize : {false, true}) {
        auto output = device.create_buffer<int2>(input.size());
        const auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(pairs, output), unsigned(input.size())));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(output.download());
        for (unsigned i = 0; i < input.size(); ++i) {
            const int expected = input[i][0] % input[i][1];
            check(actual[i] == int2{expected, expected}, "signed remainder differs from truncating integer division");
        }
    }
}
void records(Device &device) {
    Callable<Pair(Pair, Pair &)> advance = [](Value<Pair> before, Var<Pair> &state) -> Value<Pair> {
        state = Value<Pair>{state.y, state.x + 1.f};
        if_(before.x < 0.f, [&] { return_(state); });
        return before;
    };
    check(!advance.build_error(), "natural record callable failed recording");
    Kernel1D kernel = [advance](BufferRead<float> input, BufferWrite<float4> out) {
        Var index{dispatch_id().x};
        Var<State> state{Value<Pair>{input.read(index), 7.f}};
        const Value original{state};
        Var independent{original};
        state.pair = Value<Pair>{state.pair.y, state.pair.x};
        auto &alias = state.pair;
        state.pair = alias;
        state.pair = std::move(alias); // Assignment writes values; it does not transfer the handle.
        const auto swapped = snapshot(state.pair);
        state.history[0] = state.pair.x;
        state.history[1] = state.pair.y;
        state.history[0] = state.history[1];
        const auto first = advance(state.pair, state.pair);
        const auto second = advance(state.pair, state.pair);
        independent.pair = Pair{11.f, 13.f};
        Var<Pair> temporary{17.f, 19.f};
        independent.pair = std::move(temporary);
        temporary.x = 23.f;
        out.write(index * 5u, make_float4(original.pair.x, original.pair.y, swapped.x, swapped.y));
        out.write(index * 5u + 1u, make_float4(first.x, first.y, second.x, second.y));
        out.write(index * 5u + 2u, make_float4(state.pair.x, state.pair.y, state.history[0], state.history[1]));
        out.write(index * 5u + 3u,
                  make_float4(independent.pair.x, independent.pair.y, temporary.x, cast<float>(state.count)));
        for_(state.count, [&](UInt) { state.pair.x = state.pair.x + 1.f; });
        out.write(index * 5u + 4u, make_float4(first.x, first.y, state.pair.x, state.pair.y));
    };
    check(!kernel.build_error(), "natural record kernel failed recording");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
    const std::array values{-2.f, 2.f, 5.f};
    auto input = require(device.create_buffer<float>(values));
    for (bool optimize : {false, true}) {
        auto output = device.create_buffer<float4>(values.size() * 5u);
        const auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(input, output), unsigned(values.size())));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(output.download());
        for (unsigned i = 0; i < values.size(); ++i) {
            const auto x = values[i];
            check(actual[i * 5] == float4{x, 7.f, 7.f, x}, "record initialization or whole alias assignment changed");
            check(actual[i * 5 + 1] == float4{7.f, x, x < 0.f ? 8.f : x, x < 0.f ? x + 1.f : 8.f},
                  "by-value call input or branch return lost its snapshot");
            check(actual[i * 5 + 2] == float4{8.f, x + 1.f, x, x}, "mutable reference or array field update changed");
            check(actual[i * 5 + 3] == float4{17.f, 19.f, 23.f, 3.f},
                  "move assignment rebound a handle or lost defaults");
            check(actual[i * 5 + 4] == float4{7.f, x, 11.f, x + 1.f}, "retained result changed through a loop");
        }
    }
}
void expressions(Device &device) {
    Kernel1D kernel = [](BufferRead<unsigned> input, BufferWrite<uint4> out) {
        Var index{dispatch_id().x};
        Var bits{input.read(index)};
        Var<float> value = bitcast<float>(bits);
        const Value snapshot{value};
        value = value;
        out.write(index * 2u, make_uint4(bitcast<unsigned>(value), bitcast<unsigned>(snapshot), ~bits, bits << 1u));
        Var<float> a{3.f}, b{4.f};
        Var<float3> vector{make_float3(a, b, 0.f)};
        Var<float2x2> matrix{make_float2x2(make_float2(1.f, 2.f), make_float2(3.f, 4.f))};
        const auto transposed = transpose(matrix);
        const auto math = sqrt(a * a + b * b) + length(vector) + determinant(matrix) +
                          extract<0>(extract<1>(transposed)) + horner(a, std::array{1.f, 2.f});
        Var<bool> running{isfinite(a) & (math == 17.f)};
        Var<unsigned> visits{0u};
        while_([&]() -> const Var<bool> & { return running; },
               [&] {
                   visits = visits + 1u;
                   running = false;
               });
        const auto normalized = normalize(vector);
        out.write(index * 2u + 1u, make_uint4(visits, cast<unsigned>(min(a, b)), cast<unsigned>(extract<1>(vector)),
                                              cast<unsigned>(extract<0>(normalized) * 5.f)));
    };
    check(!kernel.build_error(), "natural expression kernel failed recording");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
    const std::array words{0u, 0x80000000u, 1u, 0x80000001u, 0x7f800000u, 0xff800000u, 0x7fc12345u};
    auto input = require(device.create_buffer<unsigned>(words));
    for (bool optimize : {false, true}) {
        auto output = device.create_buffer<uint4>(words.size() * 2u);
        const auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(input, output), unsigned(words.size())));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(output.download());
        for (unsigned i = 0; i < words.size(); ++i) {
            check(actual[i * 2] == uint4{words[i], words[i], ~words[i], words[i] << 1u},
                  "natural reads or self-assignment changed float bits or integer operators");
            check(actual[i * 2 + 1] == uint4{1u, 3u, 4u, 3u},
                  "natural math, resource argument or loop condition changed");
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        lifetime();
        auto result = tests::create_device(argc > 1 ? argv[1] : "");
        if (!result && result.error().code == ErrorCode::backend_unavailable) return 77;
        auto device = require(std::move(result));
        components(device);
        mutable_components(device);
        records(device);
        expressions(device);
        compound_assignment(device);
        signed_remainder(device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
