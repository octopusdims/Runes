#pragma once

#include <expected>
#include <string>

#include <runes/ir.hpp>
#include <runes/codegen/binding_layout.hpp>

namespace runes::codegen {

struct MslArtifact {
    std::string source;
    BindingLayout bindings;
    // Requires native buffer FP32 atomic-add support and MSL 3.0 or later.
    bool uses_float_atomic_add{false};
    bool uses_tile_matmul{false};
};

struct MslOptions {
    // Device pointers in separate Metal kernel arguments cannot overlap.
    // Place resources in one argument buffer when overlapping bindings are used.
    bool force_argument_buffer{false};
    bool native_tile_matmul{false};
    std::uint32_t threadgroup_size{1};
    std::size_t max_shared_bytes{32768};
    // Strict predicates use IEEE bit ordering independently of GPU denormal modes.
    bool fast_math{false};
};

[[nodiscard]] std::expected<MslArtifact, Error> compile_msl(const ir::Function &function);
[[nodiscard]] std::expected<MslArtifact, Error> compile_msl(const ir::Function &function, MslOptions options);

[[nodiscard]] std::expected<std::string, Error> generate_msl(const ir::Function &function);

} // namespace runes::codegen
