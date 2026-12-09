#include <runes/graphics/device_interface.hpp>
#include <runes/compiler.hpp>
namespace runes::graphics {
std::expected<void, Error> validate_graphics_pipeline(const ir::Function &vertex,
    const ir::Function &fragment, const VertexLayout &layout) {
    return compiler::validate_graphics_pipeline(vertex, fragment, layout);
}
} // namespace runes::graphics
