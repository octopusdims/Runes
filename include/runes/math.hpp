#pragma once

#include <runes/math/types.hpp>
#include <runes/math/host.hpp>
#include <runes/math/functions.hpp>
#include <runes/math/floating_point.hpp>
#include <runes/math/matrix.hpp>
#include <runes/math/polynomial.hpp>

namespace runes {
using dsl::min;
using dsl::max;
using dsl::abs;
using dsl::clamp;
using dsl::splat;
using dsl::scale;
using dsl::dot;
using dsl::cross;
using dsl::sqrt;
using dsl::sin;
using dsl::cos;
using dsl::floor;
using dsl::atan2;
using dsl::acos;
using dsl::exp;
using dsl::pow;
using dsl::exp2;
using dsl::log2;
using dsl::fma;
using dsl::determinant;
using dsl::isfinite;
using dsl::next_float_up;
using dsl::next_float_down;
using dsl::nextafter;
using dsl::horner;
using dsl::length_squared;
using dsl::length;
using dsl::normalize;
using dsl::normalize_safe;
using dsl::transpose;
} // namespace runes
