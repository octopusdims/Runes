#pragma once

#include <runes/raytracing/ray.hpp>
#include <runes/raytracing/hit.hpp>
#include <runes/raytracing/mesh.hpp>
#include <runes/raytracing/accel.hpp>
#include <runes/raytracing/device.hpp>
#include <runes/raytracing/trace.hpp>

namespace runes {
using dsl::Ray;
using dsl::Hit;
using dsl::AccelRef;
using dsl::trace_closest;
using dsl::occluded;
} // namespace runes
