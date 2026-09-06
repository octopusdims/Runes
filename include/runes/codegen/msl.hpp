#pragma once

#include <expected>
#include <string>

#include <runes/ir.hpp>
#include <runes/codegen/binding_layout.hpp>

namespace runes::codegen {

struct MslArtifact {
    std::string source;
    BindingLayout bindings;
};

[[nodiscard]] std::expected<MslArtifact, Error> compile_msl(const ir::Function &function);

[[nodiscard]] std::expected<std::string, Error> generate_msl(const ir::Function &function);

} // namespace runes::codegen
