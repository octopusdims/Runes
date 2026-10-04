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
};

[[nodiscard]] std::expected<MslArtifact, Error> compile_msl(const ir::Function &function);

[[nodiscard]] std::expected<std::string, Error> generate_msl(const ir::Function &function);

} // namespace runes::codegen
