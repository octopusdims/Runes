#include <runes/dsl/precision.hpp>
#include <runes/math/precision.hpp>
#include "../common/backend_device.hpp"
#include "../common/precision_reference.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace runes;
namespace {
template<typename T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
}
void equal(std::uint32_t actual, std::uint32_t expected, std::uint32_t input,
           const char *operation) {
    if (actual != expected) throw std::runtime_error(std::string(operation) +
        " input=" + std::to_string(input) + " actual=" + std::to_string(actual) +
        " expected=" + std::to_string(expected));
}
constexpr auto bits(float value) { return std::bit_cast<std::uint32_t>(value); }
static_assert(precision::encode_f16(1.f) == 0x3c00u);
static_assert(precision::encode_f16(65520.f) == 0x7c00u);
static_assert(precision::encode_f16(-0.f) == 0x8000u);
static_assert(bits(precision::decode_bf16(0x8000u)) == 0x80000000u);

void host_contracts() {
    for (unsigned i = 0; i != 65536; ++i) {
        const auto h = static_cast<std::uint16_t>(i);
        equal(bits(precision::decode_f16(h)), bits(precision_reference::decode(h, false)), i, "host f16 widen");
        equal(bits(precision::decode_bf16(h)), bits(precision_reference::decode(h, true)), i, "host bf16 widen");
    }
    for (const bool bf16 : {false, true}) {
        const unsigned infinity = bf16 ? 0x7f80 : 0x7c00;
        for (unsigned i = 0; i < infinity; ++i) {
            const auto a = precision_reference::magnitude(static_cast<std::uint16_t>(i), bf16);
            const auto b = precision_reference::magnitude(static_cast<std::uint16_t>(i + 1), bf16);
            const auto midpoint = static_cast<float>((a + b) * .5L);
            // BF16's first subnormal midpoint is representable in FP32 too.
            for (const auto value : {std::nextafter(midpoint, 0.f), midpoint,
                                     std::nextafter(midpoint, std::numeric_limits<float>::infinity())}) {
                for (const float sign : {1.f, -1.f}) {
                    const float x = std::copysign(value, sign);
                    const auto actual = bf16 ? precision::encode_bf16(x) : precision::encode_f16(x);
                    equal(actual, precision_reference::encode(x, bf16), bits(x), "host midpoint RNE");
                }
            }
        }
    }
}

std::vector<std::uint32_t> narrowing_inputs() {
    std::vector<std::uint32_t> values{0u, 0x80000000u, 1u, 0x80000001u, 0x7fffffu, 0x800000u,
        0x33000000u, 0x33000001u, 0x32ffffffu, 0x387fffffu, 0x38800000u, 0x477fefffu,
        0x477ff000u, 0x477ff001u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
        0x7f800001u, 0xff800001u, 0x7fc00000u, 0xffcfffffu, 0xffffffffu};
    for (const bool bf16 : {false, true}) {
        const unsigned infinity = bf16 ? 0x7f80 : 0x7c00;
        for (unsigned i = 0; i < infinity; i += 29) {
            const auto midpoint = static_cast<float>((precision_reference::magnitude(static_cast<std::uint16_t>(i), bf16) +
                precision_reference::magnitude(static_cast<std::uint16_t>(i + 1), bf16)) * .5L);
            for (const auto value : {std::nextafter(midpoint, 0.f), midpoint,
                                     std::nextafter(midpoint, std::numeric_limits<float>::infinity())}) {
                values.push_back(bits(value));
                values.push_back(bits(value) | 0x80000000u);
            }
        }
    }
    std::uint32_t rng = 0x5eed1632u;
    for (unsigned i = 0; i < 8192; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        values.push_back(rng);
    }
    return values;
}

void device_conversions(Device &device) {
    Kernel1D widen = [](BufferWrite<uint4> output) {
        const auto id = dispatch_id().x;
        // Upper bits must not participate in either decoder.
        const auto f = dsl::fp16_value(id | 0xabcd0000u);
        const auto b = dsl::bf16_value(id | 0xabcd0000u);
        output.write(id, make_uint4(bitcast<std::uint32_t>(f), bitcast<std::uint32_t>(b),
                                   dsl::fp16_bits(f), dsl::bf16_bits(b)));
    };
    auto output = device.create_buffer<uint4>(65536);
    auto pipeline = require(device.compile(widen));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 65536u, 64u));
    require(require(device.submit(std::move(commands))).wait());
    const auto wide = require(output.download());
    for (unsigned i = 0; i < wide.size(); ++i) {
        for (unsigned format = 0; format != 2; ++format) {
            const auto expected = precision_reference::decode(static_cast<std::uint16_t>(i), format != 0);
            equal(wide[i][format], bits(expected), i, "device widen");
            equal(wide[i][format + 2], precision_reference::encode(expected, format != 0), i, "device roundtrip");
        }
    }
    const auto inputs = narrowing_inputs();
    auto source = require(device.create_buffer<std::uint32_t>(std::span{inputs}));
    auto narrowed = device.create_buffer<uint2>(inputs.size());
    Kernel1D narrow = [](BufferRead<std::uint32_t> input, BufferWrite<uint2> result) {
        const auto id = dispatch_id().x;
        const auto x = bitcast<float>(input.read(id));
        result.write(id, make_uint2(dsl::fp16_bits(x), dsl::bf16_bits(x)));
    };
    for (const bool fast_math : {false, true}) {
        auto prepared = require(device.compile(narrow, {.fast_math = fast_math}));
        CommandEncoder encoded;
        require(encoded.dispatch(prepared(source, narrowed), static_cast<std::uint32_t>(inputs.size()), 64u));
        require(require(device.submit(std::move(encoded))).wait());
        const auto actual = require(narrowed.download());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto value = std::bit_cast<float>(inputs[i]);
            equal(actual[i][0], precision_reference::encode(value, false), inputs[i], "device f16 narrow");
            equal(actual[i][1], precision_reference::encode(value, true), inputs[i], "device bf16 narrow");
        }
    }
    std::cout << "65536 encodings widened/roundtripped per format; " << inputs.size()
              << " narrowing inputs per format and fast-math setting\n";
}
} // namespace

int main(int argc, char **argv) {
    try {
        host_contracts();
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        device_conversions(*device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
