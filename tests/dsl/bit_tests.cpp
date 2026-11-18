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
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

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
void equal(std::uint32_t actual, std::uint32_t expected, const char *operation) {
    if (actual != expected) {
        throw std::runtime_error{std::string{operation} + ": actual=" + std::to_string(actual) +
                                 ", expected=" + std::to_string(expected)};
    }
}
template<typename T> concept HasShift = requires(T x) { x << 32u; x >> 32u; };
template<typename To, typename From> concept HasBitcast = requires(From x) { bitcast<To>(x); };
template<typename T> concept HasNext = requires(T x) { next_float_up(x); next_float_down(x); };
static_assert(HasShift<UInt> && !HasShift<Int> && !HasShift<Float> && !HasShift<UInt3>);
static_assert(HasBitcast<float, UInt> && HasBitcast<uint3, Float3> && HasBitcast<int4, UInt4>);
static_assert(!HasBitcast<bool, UInt> && !HasBitcast<float, Bool> && !HasBitcast<float3, UInt4>);
static_assert(!HasBitcast<float3x3, dsl::Value<float3x3>> && HasNext<Float> && !HasNext<Float3>);

void contracts() {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> out) {
        const auto x = def(0x80000000u);
        out.write(0u, (x >> 32u) << 33u);
        out.write(1u, bitcast<std::uint32_t>(bitcast<float>(x)));
    };
    check(!kernel.build_error(), "bit operations recording failed");
    const auto &f = runes::tests::executable(kernel);
    const auto shift = std::find_if(f.nodes.begin(), f.nodes.end(), [](const auto &n) {
                           return n.kind == ir::NodeKind::binary && n.binary == runes::BinaryOp::shift_right;
                       })->id;
    const auto bits = std::find_if(f.nodes.begin(), f.nodes.end(), [](const auto &n) {
        return n.kind == ir::NodeKind::bitcast;
    })->id;
    check(ir::dump(f).find("bitcast") != std::string::npos, "bitcast omitted from dump");
    auto changed = f;
    changed.node(shift).binary = runes::BinaryOp::shift_left;
    require(ir::validate(changed));
    check(ir::stable_hash(f) != ir::stable_hash(changed), "shift operation omitted from hash");
    auto invalid = f;
    invalid.node(bits).type = runes::type_of<bool>();
    check(!ir::validate(invalid), "bool bitcast accepted");
    invalid = f;
    invalid.node(bits).type = runes::type_of<float3>();
    check(!ir::validate(invalid), "bitcast shape change accepted");
    invalid = f;
    invalid.node(bits).operands[1] = f.node(bits).operands[0];
    check(!ir::validate(invalid), "bitcast extra operand accepted");
    invalid = f;
    invalid.node(bits).operands[0] = bits;
    check(!ir::validate(invalid), "bitcast cycle accepted");
    invalid = f;
    auto &statements = invalid.block(invalid.entry_block).statements;
    std::swap(statements[0], statements[1]);
    check(!ir::validate(invalid), "shift source use before declaration accepted");
    Kernel1D addition = [](BufferWrite<float> out) { out.write(0u, def(1.f) + 2.f); };
    invalid = runes::tests::executable(addition);
    for (auto &n : invalid.nodes) {
        if (n.kind == ir::NodeKind::binary) {
            n.binary = runes::BinaryOp::shift_left;
        }
    }
    check(!ir::validate(invalid), "f32 shift accepted");
#ifdef RUNES_TEST_MSL
    Kernel1D shift_only = [](BufferWrite<std::uint32_t> out) { out.write(0u, def(1u) >> 32u); };
    const auto msl_shift = require(codegen::compile_msl(runes::tests::executable(shift_only)));
    check(msl_shift.source.find(">> (32u & 31u)") != std::string::npos,
          "MSL did not mask shift count");
    Kernel1D bit_only = [](BufferWrite<float> out) { out.write(0u, bitcast<float>(def(1u))); };
    const auto msl_bits = require(codegen::compile_msl(runes::tests::executable(bit_only)));
    check(msl_bits.source.find("as_type<float>") != std::string::npos,
          "MSL bitcast lowering missing");
#endif
#ifdef RUNES_TEST_SPIRV
    const auto spv = require(codegen::compile_spirv(f));
    check(spv.assembly.find("OpShiftRightLogical") != std::string::npos &&
          spv.assembly.find("OpBitwiseAnd") != std::string::npos &&
          spv.assembly.find("OpBitcast") != std::string::npos, "SPIR-V bit lowering missing");
#endif
    std::optional<Value<float>> escaped;
    Kernel1D first = [&] { escaped.emplace(def(1.f)); };
    Kernel1D second = [&] { (void)bitcast<std::uint32_t>(*escaped); };
    check(!first.build_error() && second.build_error(), "cross-recording bitcast accepted");
}

void shifts(Device &device) {
    const std::array<std::uint32_t, 8> inputs{0u, 1u, 3u, 0x80000000u, 0xffffffffu,
                                           0x12345678u, 0xdeadbeefu, 0x7fffffffu};
    const std::array<std::uint32_t, 8> counts{0u, 1u, 31u, 32u, 33u, 63u, 64u, 0xffffffffu};
    Kernel1D kernel = [](BufferRead<std::uint32_t> in, BufferRead<std::uint32_t> shifts,
                         BufferWrite<std::uint32_t> out) {
        const auto i = dispatch_id().x;
        const auto x = in.read(i / 8u);
        const auto count = shifts.read(i % 8u);
        out.write(i * 3u, x << count);
        out.write(i * 3u + 1u, x >> count);
        // The mixed runtime shift used by a PCG-style integer hash.
        const auto state = x * 747796405u + 2891336453u;
        const auto word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        out.write(i * 3u + 2u, (word >> 22u) ^ word);
    };
    auto input = require(device.create_buffer<std::uint32_t>(std::span{inputs}));
    auto shift_counts = require(device.create_buffer<std::uint32_t>(std::span{counts}));
    auto output = device.create_buffer<std::uint32_t>(inputs.size() * counts.size() * 3);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, shift_counts, output), 64u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        for (std::size_t j = 0; j < counts.size(); ++j) {
            const auto offset = (i * counts.size() + j) * 3;
            const auto x = inputs[i], shift = counts[j] & 31u;
            equal(values[offset], x << shift, "masked left shift");
            equal(values[offset + 1], x >> shift, "masked right shift");
            const auto state = x * 747796405u + 2891336453u;
            const auto word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
            equal(values[offset + 2], (word >> 22u) ^ word, "integer hash");
        }
    }
}

std::uint32_t next_reference(std::uint32_t x, std::uint32_t toward) {
    if ((x & 0x7fffffffu) > 0x7f800000u) { return x; }
    if ((toward & 0x7fffffffu) > 0x7f800000u) { return toward; }
    return std::bit_cast<std::uint32_t>(std::nextafter(std::bit_cast<float>(x),
                                                     std::bit_cast<float>(toward)));
}

void adjacent_values(Device &device) {
    const std::array<std::uint32_t, 18> inputs{0u, 0x80000000u, 1u, 0x80000001u,
        0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u, 0x3f800000u, 0xbf800000u,
        0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7fc12345u, 0xffc12345u,
        0x7f812345u, 0xff812345u};
    Kernel1D kernel = [](BufferRead<std::uint32_t> in, BufferWrite<std::uint32_t> out) {
        const auto i = dispatch_id().x;
        const auto x = bitcast<float>(in.read(i / 18u));
        const auto y = bitcast<float>(in.read(i % 18u));
        out.write(i * 4u, bitcast<std::uint32_t>(next_float_up(x)));
        out.write(i * 4u + 1u, bitcast<std::uint32_t>(next_float_down(x)));
        out.write(i * 4u + 2u, bitcast<std::uint32_t>(nextafter(x, y)));
        out.write(i * 4u + 3u, bitcast<std::uint32_t>(bitcast<std::int32_t>(x)));
    };
    auto input = require(device.create_buffer<std::uint32_t>(std::span{inputs}));
    auto output = device.create_buffer<std::uint32_t>(inputs.size() * inputs.size() * 4);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), 324u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        for (std::size_t j = 0; j < inputs.size(); ++j) {
            const auto offset = (i * inputs.size() + j) * 4;
            equal(values[offset], next_reference(inputs[i], 0x7f800000u), "next float up");
            equal(values[offset + 1], next_reference(inputs[i], 0xff800000u), "next float down");
            equal(values[offset + 2], next_reference(inputs[i], inputs[j]), "nextafter");
            equal(values[offset + 3], inputs[i], "scalar bitcast roundtrip");
        }
    }
}

void adjacent_bit_patterns(Device &device) {
    std::vector<uint2> inputs;
    std::uint32_t state = 0x791afu;
    const auto random_bits = [&] {
        state = 1664525u * state + 1013904223u;
        return state;
    };
    // Exercise both sides of every exponent transition, including zero,
    // subnormal/normal boundaries, finite/infinite values and NaN payloads.
    for (unsigned exponent = 0; exponent < 256; ++exponent)
        for (unsigned sign = 0; sign < 2; ++sign)
            for (int delta = -16; delta <= 16; ++delta)
                inputs.push_back({(sign << 31u) + (exponent << 23u) + std::uint32_t(delta), random_bits()});
    for (unsigned i = 0; i < 262144; ++i) {
        const auto x = random_bits(), y = random_bits();
        inputs.push_back({x, y});
    }
    Kernel1D kernel = [](BufferRead<uint2> in, BufferWrite<uint4> out) {
        const auto i = dispatch_id().x;
        const auto pair = in.read(i);
        const auto x = bitcast<float>(extract<0>(pair)), y = bitcast<float>(extract<1>(pair));
        out.write(i, make_uint4(bitcast<std::uint32_t>(next_float_up(x)),
                               bitcast<std::uint32_t>(next_float_down(x)),
                               bitcast<std::uint32_t>(nextafter(x, y)),
                               bitcast<std::uint32_t>(nextafter(y, x))));
    };
    auto input = require(device.create_buffer<uint2>(std::span{inputs}));
    auto output = device.create_buffer<uint4>(inputs.size());
    for (const bool fast_math : {false, true}) {
        auto pipeline = require(device.compile(kernel, {.fast_math = fast_math, .initial_threadgroup = {64, 1, 1}}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(inputs.size()), 64u));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto x = inputs[i][0], y = inputs[i][1];
            const std::array expected{next_reference(x, 0x7f800000u), next_reference(x, 0xff800000u),
                                      next_reference(x, y), next_reference(y, x)};
            for (unsigned lane = 0; lane < 4; ++lane) {
                if (values[i][lane] != expected[lane])
                    throw std::runtime_error("adjacent bit pattern=" + std::to_string(x) +
                        " toward=" + std::to_string(y) + " lane=" + std::to_string(lane) +
                        " fast_math=" + std::to_string(fast_math) +
                        " actual=" + std::to_string(values[i][lane]) +
                        " expected=" + std::to_string(expected[lane]));
            }
        }
    }
}

template<typename U, typename I, typename F>
void vector_roundtrip(Device &device, const std::array<U, 2> &inputs) {
    Kernel1D kernel = [](BufferRead<U> in, BufferWrite<U> out) {
        const auto i = dispatch_id().x;
        out.write(i, bitcast<U>(bitcast<I>(bitcast<F>(in.read(i)))));
    };
    auto input = require(device.create_buffer<U>(std::span{inputs}));
    auto output = device.create_buffer<U>(inputs.size());
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), 2u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    check(values[0] == inputs[0] && values[1] == inputs[1], "vector bitcast changed components");
}

void vectors_and_snapshots(Device &device) {
    vector_roundtrip<uint2, int2, float2>(device,
        {uint2{0x80000000u, 0x7fc12345u}, uint2{1u, 0xff800000u}});
    vector_roundtrip<uint3, int3, float3>(device,
        {uint3{0x80000000u, 0x7fc12345u, 1u}, uint3{0x7f800000u, 0xff800000u, 0xdeadbeefu}});
    vector_roundtrip<uint4, int4, float4>(device,
        {uint4{0x80000000u, 0x7fc12345u, 1u, 0x7f812345u},
         uint4{0x7f800000u, 0xff800000u, 0xdeadbeefu, 0xff812345u}});

    Callable<float(float)> adjacent = [](Float x) { return next_float_up(x); };
    Kernel1D snapshots = [adjacent](BufferReadWrite<std::uint32_t> buffer) {
        Var<std::uint32_t> x = buffer.read(0u);
        const auto saved = bitcast<float>(x.load());
        const auto shifted = x.load() >> 33u;
        x.store(0u);
        buffer.write(0u, 0u);
        buffer.write(1u, bitcast<std::uint32_t>(saved));
        buffer.write(2u, shifted);
        for_(3u, [&](UInt i) {
            buffer.write(i + 3u, bitcast<std::uint32_t>(adjacent(bitcast<float>(i))));
        });
        if_(shifted != 0u, [&] { buffer.write(6u, bitcast<std::uint32_t>(nextafter(saved, 0.f))); });
    };
    const std::array initial{0x3f800000u, 0u, 0u, 0u, 0u, 0u, 0u};
    auto data = require(device.create_buffer<std::uint32_t>(std::span{initial}));
    auto snapshot_pipeline = require(device.compile(snapshots));
    CommandEncoder snapshot_commands;
    require(snapshot_commands.dispatch(snapshot_pipeline(data), 1u, 1u));
    require(require(device.submit(std::move(snapshot_commands))).wait());
    const auto actual = require(data.download());
    const std::array expected{0u, 0x3f800000u, 0x1fc00000u, 1u, 2u, 3u, 0x3f7fffffu};
    for (std::size_t i = 0; i < expected.size(); ++i) { equal(actual[i], expected[i], "bit snapshot/callable/loop"); }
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
        shifts(*device);
        adjacent_values(*device);
        adjacent_bit_patterns(*device);
        vectors_and_snapshots(*device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
