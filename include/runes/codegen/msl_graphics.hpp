#pragma once
#include <runes/codegen/binding_layout.hpp>
#include <runes/graphics/vertex_attribute.hpp>
#include <runes/ir.hpp>

namespace runes::codegen {
struct GraphicsMslArtifact {
    std::string source;
    codegen::BindingLayout vertex_bindings;
    codegen::BindingLayout fragment_bindings;
};

[[nodiscard]] std::expected<GraphicsMslArtifact, Error>
compile_graphics_msl(const ir::Function &vertex, const ir::Function &fragment, const graphics::VertexLayout &layout);

[[nodiscard]] std::expected<std::string, Error>
generate_graphics_msl(const ir::Function &vertex, const ir::Function &fragment, const graphics::VertexLayout &layout);

} // namespace runes::codegen
