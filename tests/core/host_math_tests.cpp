#include <runes/math/host.hpp>
#include <bit>
#include <limits>
#include <stdexcept>

using namespace runes;
void check(bool value) {
    if (!value) throw std::runtime_error("host math contract failed");
}
int main() {
    static_assert(sizeof(float3) == 16 && alignof(float3) == 16);
    static_assert(std::is_trivially_copyable_v<float3>);
    constexpr auto m = matrix_from_rows<3>({1, 2, 3, 0, 4, 5, 0, 0, 6});
    static_assert(m.columns[1][0] == 2 && m(2, 2) == 6);
    static_assert((m * identity_matrix<3>()) == m);
    static_assert(transpose(transpose(m)) == m);
    check(determinant(m) == 24);
    check(dot(float3{1, 2, 3}, float3{4, 5, 6}) == 32);
    check(cross(float3{1, 0, 0}, float3{0, 1, 0}) == float3{0, 0, 1});
    check(normalize_safe(float3{}, 1e-30f) == float3{});
    check(length(normalize(float3{3, 0, 4})) == 1);
    const float nan = std::bit_cast<float>(0x7fc00042u);
    check(std::bit_cast<unsigned>(min(nan, 1.f)) == 0x7fc00042u);
    check(min(1.f, nan) == 1.f);
    check(std::bit_cast<unsigned>(max(nan, 1.f)) == 0x7fc00042u);
    check(max(1.f, nan) == 1.f);
    check(std::bit_cast<unsigned>(min(-0.f, 0.f)) == 0x80000000u);
    check(std::bit_cast<unsigned>(min(0.f, -0.f)) == 0u);
    check(std::bit_cast<unsigned>(max(-0.f, 0.f)) == 0x80000000u);
    check(std::bit_cast<unsigned>(max(0.f, -0.f)) == 0u);
    check(std::bit_cast<unsigned>(runes::abs(-0.f)) == 0);
    check(isfinite(float3{1, nan, std::numeric_limits<float>::infinity()}) == bool3{true, false, false});
}
