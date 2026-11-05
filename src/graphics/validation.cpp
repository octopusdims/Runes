#include <runes/graphics/device_interface.hpp>
#include <functional>
#include <map>

namespace runes::graphics::detail {
namespace {
void visit_statements(const ir::Function &function, ir::BlockId block,
                      const std::function<void(const ir::Statement &)> &visitor) {
    for (const auto &statement : function.block(block).statements) {
        visitor(statement);
        if (statement.body != ir::invalid_block) {
            visit_statements(function, statement.body, visitor);
        }
        if (statement.else_body != ir::invalid_block) {
            visit_statements(function, statement.else_body, visitor);
        }
    }
}

} // namespace
std::expected<void, Error> validate_graphics_pipeline(const ir::Function &vertex, const ir::Function &fragment,
                                                      const VertexLayout &layout) {
    if (vertex.entry != runes::EntryKind::vertex || fragment.entry != runes::EntryKind::fragment)
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "graphics pipeline requires vertex and fragment entries"});
    if (auto r = ir::validate(vertex); !r) return r;
    if (auto r = ir::validate(fragment); !r) return r;
    if (!layout.stride())
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "vertex layout stride must be positive"});
    std::map<unsigned, runes::Type> varyings;
    bool position = false, color = false;
    visit_statements(vertex, vertex.entry_block, [&](const auto &s) {
        position |= s.kind == ir::StatementKind::set_position;
        if (s.kind == ir::StatementKind::set_varying) varyings[s.index] = vertex.node(s.operands[0]).type;
    });
    visit_statements(fragment, fragment.entry_block,
                     [&](const auto &s) { color |= s.kind == ir::StatementKind::set_color && s.index == 0; });
    if (!position || !color)
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "graphics stages must write Position and color attachment 0"});
    std::map<unsigned, VertexAttributeDesc> attributes;
    for (auto &a : layout.attributes()) {
        if (!attributes.emplace(a.location, a).second)
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "vertex layout contains a duplicate location"});
    }
    for (auto &n : vertex.nodes)
        if (n.kind == ir::NodeKind::stage_input) {
            auto a = attributes.find(n.index);
            if (a == attributes.end() || a->second.type != n.type)
                return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                             .message = "vertex attribute location/type mismatch",
                                             .location = n.location});
            const auto host_size = n.type.storage_scalar_count() * (n.type.is_bool() ? 1u : 4u);
            if (a->second.offset > layout.stride() || host_size > layout.stride() - a->second.offset)
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                             .message = "vertex attribute exceeds the declared stride",
                                             .location = n.location});
        }
    for (auto &n : fragment.nodes)
        if (n.kind == ir::NodeKind::stage_input) {
            auto v = varyings.find(n.index);
            if (v == varyings.end() || v->second != n.type)
                return std::unexpected(
                    Error{.code = ErrorCode::type_mismatch,
                          .message = "fragment varying is not produced with the same type by the vertex stage",
                          .location = n.location});
        }
    return {};
}

} // namespace runes::graphics::detail
