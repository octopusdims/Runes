#pragma once

#include <runes/dsl/kernel.hpp>
#include <runes/runtime/pipeline.hpp>
#include <runes/dsl/builtin.hpp>
#include <runes/dsl/shared.hpp>

namespace runes {
using dsl::Kernel1D;
using dsl::Kernel2D;
using dsl::Kernel3D;
using dsl::set_block_size;
using dsl::ThreadgroupArray;
using dsl::dispatch_id;
using dsl::dispatch_size;
using dsl::thread_id;
using dsl::threadgroup_id;
using dsl::threadgroup_size;
using dsl::threadgroup_barrier;
} // namespace runes
