#include <runes/detail/data_io.hpp>

#include <array>
#include <bit>
#include <iostream>

using namespace runes;
namespace rd = runes::detail;

namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error{message};
}

template <typename T, std::size_t N> void round_trip(const std::array<T, N> &input) {
    const auto packed = rd::pack_storage<T>(input);
    std::array<T, N> output;
    rd::unpack_storage<T>(packed, output);
    check(rd::semantic_words<T>(input) == rd::semantic_words<T>(output), "storage changed semantic bits");
    check(packed == rd::pack_storage<T>(output), "storage representation is not stable");
    check(rd::pack_storage<T>({}).empty(), "empty packing produced bytes");
    rd::unpack_storage<T>({}, {});
    for (const auto size : {packed.size() - 1, packed.size() + 1}) {
        bool rejected = false;
        try {
            rd::unpack_storage<T>(std::vector<std::byte>(size), output);
        } catch (const std::length_error &) {
            rejected = true;
        }
        check(rejected, "storage accepted a mismatched byte count");
    }
}

void primitive_storage() {
    const auto nan = std::bit_cast<float>(0x7fc12345u);
    const auto tiny = std::bit_cast<float>(1u);
    round_trip(std::array{0.f, -0.f, nan, tiny});
    round_trip(std::array{std::int32_t{-1}, std::int32_t{-2147483647}, std::int32_t{2147483647}});
    round_trip(std::array{0u, 0x80000000u, 0xffffffffu});
    round_trip(std::array{float2{-0.f, nan}, float2{tiny, 3.f}});
    round_trip(std::array{float4{-0.f, nan, tiny, 3.f}, float4{5.f, 6.f, 7.f, 8.f}});
    round_trip(std::array{int2{-1, 2}, int2{-3, 4}});
    round_trip(std::array{int4{-1, 2, -3, 4}, int4{5, -6, 7, -8}});
    round_trip(std::array{uint2{1, 0xffffffffu}, uint2{3, 4}});
    round_trip(std::array{uint4{1, 0xffffffffu, 3, 4}, uint4{5, 6, 7, 8}});
    round_trip(std::array{true, false, true});
    round_trip(std::array{bool2{true, false}, bool2{false, true}});
    round_trip(std::array{bool3{true, false, true}, bool3{false, true, false}});
    round_trip(std::array{bool4{true, false, true, false}, bool4{false, true, false, true}});
    round_trip(std::array{float2x2{{float2{-0.f, nan}, float2{tiny, 4.f}}},
                          float2x2{{float2{5.f, 6.f}, float2{7.f, 8.f}}}});
    round_trip(std::array{float4x4{{float4{-0.f, nan, tiny, 4.f}, float4{5.f, 6.f, 7.f, 8.f},
                                   float4{9.f, 10.f, 11.f, 12.f}, float4{13.f, 14.f, 15.f, 16.f}}}});
}

void padded_storage() {
    float3 vector;
    std::memset(&vector, 0xa5, sizeof(vector));
    vector[0] = 1.f;
    vector[1] = -0.f;
    vector[2] = 3.f;
    const auto bytes = rd::pack_storage<float3>(std::span{&vector, 1});
    const std::array<std::uint32_t, 4> expected{0x3f800000u, 0x80000000u, 0x40400000u, 0};
    check(std::memcmp(bytes.data(), expected.data(), bytes.size()) == 0, "float3 padding is not canonical");
    round_trip(std::array{vector, vector});
    round_trip(std::array{int3{-1, 2, -3}, int3{4, -5, 6}});
    round_trip(std::array{uint3{1, 0xffffffffu, 3}, uint3{4, 5, 6}});

    float3x3 matrix;
    std::memset(&matrix, 0xa5, sizeof(matrix));
    for (unsigned column = 0; column < 3; ++column)
        for (unsigned row = 0; row < 3; ++row) matrix(row, column) = vector[row];
    const auto packed = rd::pack_storage<float3x3>(std::span{&matrix, 1});
    for (unsigned column = 0; column < 3; ++column)
        check(std::memcmp(packed.data() + column * 16, expected.data(), 16) == 0,
              "float3x3 column padding is not canonical");
    round_trip(std::array{matrix, matrix});
}
} // namespace

int main() {
    try {
        primitive_storage();
        padded_storage();
        std::cout << "Data storage tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
