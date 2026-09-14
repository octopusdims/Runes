#include <runes/math.hpp>

static_assert(sizeof(runes::float3) == 16);
static_assert(sizeof(runes::float4x4) == 64);

void use_math_umbrella(const runes::dsl::Float &x) {
    (void)runes::sqrt(x);
    (void)runes::sin(x);
    (void)runes::cos(x);
    (void)runes::floor(x);
    (void)runes::atan2(x, x);
    (void)runes::acos(x);
    (void)runes::exp(x);
    (void)runes::isfinite(x);
    (void)runes::next_float_up(x);
    (void)runes::next_float_down(x);
    (void)runes::nextafter(x, x);
}
