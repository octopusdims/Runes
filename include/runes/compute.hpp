#pragma once

#include <runes/compute/kernel.hpp>
#include <runes/compute/pipeline.hpp>
#include <runes/compute/builtin.hpp>
#include <runes/compute/shared.hpp>

namespace runes {
using dsl::Kernel1D;
using dsl::Kernel2D;
using dsl::Kernel3D;
using dsl::ThreadgroupArray;
using dsl::dispatch_id;
using dsl::dispatch_size;
using dsl::thread_id;
using dsl::threadgroup_id;
using dsl::threadgroup_size;
using dsl::threadgroup_barrier;
} // namespace runes
