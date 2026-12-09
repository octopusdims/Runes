#include <runes/codegen/msl_graphics.hpp>
#include <bit>
int main() {
    using namespace runes;
    ir::Function vertex, fragment;
    vertex.entry = EntryKind::vertex;
    fragment.entry = EntryKind::fragment;
    vertex.dimensions = fragment.dimensions = 0;
    vertex.nodes.push_back({.id = 0, .kind = ir::NodeKind::constant, .type = type_of<float4>(),
                           .immediate = {0, 0, 0, std::bit_cast<std::uint32_t>(1.f)}});
    fragment.nodes = vertex.nodes;
    vertex.blocks.push_back({.id = 0, .statements = {{.kind = ir::StatementKind::set_position, .operands = {0}}}});
    fragment.blocks.push_back({.id = 0, .statements = {{.kind = ir::StatementKind::set_color, .operands = {0}}}});
    const auto result = codegen::compile_graphics_msl(vertex, fragment, graphics::VertexLayout{sizeof(float4)});
    return !result || result->source.empty();
}
