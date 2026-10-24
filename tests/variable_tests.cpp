#include "backend_device.hpp"
#include <runes/codegen/msl.hpp>
#include <runes/math.hpp>
#include <array>
#include <bit>
#include <iostream>
#include <optional>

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

static_assert(!std::is_copy_constructible_v<Var<Pair>>);
static_assert(!std::is_copy_assignable_v<Value<Pair>>);
static_assert(std::is_assignable_v<Var<Pair> &, const Var<Pair> &>);
static_assert(std::is_assignable_v<Var<Pair> &, Var<Pair> &&>);
static_assert(!std::is_assignable_v<const Var<Pair> &, Pair>);
static_assert(!std::is_assignable_v<Var<float> &, Var<unsigned> &>);
static_assert(std::is_convertible_v<const Var<Pair> &, Value<Pair>>);
static_assert(!std::is_convertible_v<Var<bool>, bool>);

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
void lifetime() {
    std::optional<Var<State>> escaped;
    {
        Kernel1D owner = [&] { escaped.emplace(State{}); };
        check(!owner.build_error(), "owner failed recording");
        Kernel1D foreign_read = [&] { const Value snapshot{*escaped}; };
        Kernel1D foreign_write = [&] { escaped->pair.x = 7.f; };
        Kernel1D foreign_copy = [&] {
            Var<State> local;
            local = *escaped;
        };
        check(foreign_read.build_error() && foreign_write.build_error() && foreign_copy.build_error(),
              "natural syntax bypassed foreign recording-context checks");
    }
    Kernel1D expired = [&] { (void)def(escaped->pair); };
    check(expired.build_error().has_value(), "expired context accepted a field snapshot");
    Kernel1D moved = [] {
        Var<Pair> source{1.f, 2.f};
        auto owner = std::move(source);
        source = Pair{};
    };
    check(moved.build_error().has_value(), "assignment revived a moved-from position");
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
        const auto swapped = def(state.pair);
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
    require(codegen::compile_msl(kernel.ir_function()));
    const std::array values{-2.f, 2.f, 5.f};
    auto input = require(device.create_buffer<float>(values));
    for (bool optimize : {false, true}) {
        auto output = device.create_buffer<float4>(values.size() * 5u);
        const auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(input, output), unsigned(values.size()), 1u));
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
    require(codegen::compile_msl(kernel.ir_function()));
    const std::array words{0u, 0x80000000u, 1u, 0x80000001u, 0x7f800000u, 0xff800000u, 0x7fc12345u};
    auto input = require(device.create_buffer<unsigned>(words));
    for (bool optimize : {false, true}) {
        auto output = device.create_buffer<uint4>(words.size() * 2u);
        const auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(input, output), unsigned(words.size()), 1u));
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
        records(device);
        expressions(device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
