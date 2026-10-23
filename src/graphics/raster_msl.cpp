#include <runes/graphics.hpp>
#include <runes/ir/aggregate.hpp>
#include "../codegen/msl_expression.hpp"

#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <sstream>

namespace runes::graphics {
namespace detail {
namespace {

using codegen::detail::msl_type;
using codegen::detail::msl_storage_type;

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

[[nodiscard]] std::optional<VertexAttributeDesc> find_attribute(const VertexLayout &layout, std::uint32_t location) {
    for (const auto &attribute : layout.attributes()) {
        if (attribute.location == location) {
            return attribute;
        }
    }
    return std::nullopt;
}

class StageGenerator {
  private:
    const ir::Function &_function;
    const VertexLayout &_layout;
    std::ostringstream &_out;
    std::optional<Error> &_error;
    codegen::detail::MslExpressions _expressions;
    codegen::detail::MslLocals _locals{_function};

    void indent(std::size_t depth) {
        for (std::size_t i = 0; i < depth; ++i) {
            _out << "    ";
        }
    }

    [[nodiscard]] std::string stage_input(const ir::Node &node) {
        if (_function.entry == ir::EntryKind::fragment) {
            return "runes_in.varying" + std::to_string(node.index);
        }
        const auto attribute = find_attribute(_layout, node.index);
        if (!attribute) {
            _error = Error{.code = ErrorCode::invalid_binding,
                           .message = "vertex layout is missing location " + std::to_string(node.index),
                           .location = node.location,
                           .node_id = node.id};
            return "0";
        }
        return "(*((const device " + msl_type(node.type) + " *)(runes_vertices + runes_vertex_id * " +
               std::to_string(_layout.stride()) + "u + " + std::to_string(attribute->offset) + "u)))";
    }
    [[nodiscard]] std::string expression(ir::NodeId id) { return _expressions.expression(id); }

    void emit_atomic(const ir::Node &node, std::size_t depth) {
        _locals.add(node.id);
        indent(depth);
        const auto type = node.type.scalar == ir::ScalarKind::i32 ? "atomic_int" : "atomic_uint";
        _out << "v" << node.id << " = atomic_fetch_add_explicit((device " << type << " *)(arg" << node.index << " + "
             << expression(node.operands[0]) << "), " << expression(node.operands[1]) << ", memory_order_relaxed);\n";
    }

  public:
    StageGenerator(const ir::Function &function, const VertexLayout &layout, std::ostringstream &out,
                   std::optional<Error> &error)
        : _function{function}, _layout{layout}, _out{out}, _error{error},
          _expressions{function, error, [this](const auto &node) { return stage_input(node); }} {}

    std::string declarations(std::size_t depth) const {
        return _locals.declarations(depth) + _expressions.declarations(depth);
    }

    void emit_block(ir::BlockId block, std::size_t depth) {
        const auto &statements = _function.block(block).statements;
        for (const auto &statement : statements) {
            if (!statement.location.file.empty()) {
                indent(depth);
                _out << "// " << statement.location.file << ':' << statement.location.line << '\n';
            }
            switch (statement.kind) {
            case ir::StatementKind::tile_dot:
                _error = Error{.code = ErrorCode::invalid_program,
                               .message = "tile dot is only valid in compute entries",
                               .location = statement.location};
                break;
            case ir::StatementKind::declare_local:
                _locals.add(statement.operands[0]);
                indent(depth);
                _out << "v" << statement.operands[0] << " = ";
                if (statement.operands[1] != ir::invalid_node) {
                    _out << expression(statement.operands[1]);
                } else {
                    _out << msl_type(_function.node(statement.operands[0]).type) << "{}";
                }
                _out << ";\n";
                break;
            case ir::StatementKind::assign_local:
                indent(depth);
                _out << "v" << statement.operands[0] << " = " << expression(statement.operands[1]) << ";\n";
                break;
            case ir::StatementKind::buffer_write: {
                indent(depth);
                const auto type = _function.node(statement.operands[1]).type;
                auto value = expression(statement.operands[1]);
                if (type.is_bool()) value = msl_type({ir::ScalarKind::u32, type.lanes}) + '(' + value + ')';
                _out << codegen::detail::msl_storage_reference(
                            _function, statement.index, expression(statement.operands[0]), type, statement.byte_offset)
                     << " = " << value << ";\n";
                break;
            }
            case ir::StatementKind::texture_write:
                indent(depth);
                _out << "arg" << statement.index << ".write(" << expression(statement.operands[1]) << ", "
                     << expression(statement.operands[0]) << ");\n";
                break;
            case ir::StatementKind::private_write:
                indent(depth);
                _out << "private" << statement.index << '[' << expression(statement.operands[0])
                     << "] = " << expression(statement.operands[1]) << ";\n";
                break;
            case ir::StatementKind::set_position:
                indent(depth);
                _out << "runes_out.position = " << expression(statement.operands[0]) << ";\n";
                break;
            case ir::StatementKind::set_varying:
                indent(depth);
                _out << "runes_out.varying" << statement.index << " = " << expression(statement.operands[0]) << ";\n";
                break;
            case ir::StatementKind::set_color:
                indent(depth);
                _out << "runes_color = " << expression(statement.operands[0]) << ";\n";
                break;
            case ir::StatementKind::if_:
                indent(depth);
                _out << "if (" << expression(statement.operands[0]) << ") {\n";
                emit_block(statement.body, depth + 1u);
                indent(depth);
                _out << '}';
                if (statement.else_body != ir::invalid_block) {
                    _out << " else {\n";
                    emit_block(statement.else_body, depth + 1u);
                    indent(depth);
                    _out << '}';
                }
                _out << '\n';
                break;
            case ir::StatementKind::for_:
                _locals.add(statement.operands[0]);
                indent(depth);
                _out << "for (v" << statement.operands[0] << " = " << expression(statement.operands[1]) << "; v"
                     << statement.operands[0] << " < " << expression(statement.operands[2]) << "; v"
                     << statement.operands[0] << " += " << expression(statement.operands[3]) << ") {\n";
                emit_block(statement.body, depth + 1u);
                indent(depth);
                _out << "}\n";
                break;
            case ir::StatementKind::while_:
                indent(depth);
                _out << "while (" << expression(statement.operands[0]) << ") {\n";
                emit_block(statement.body, depth + 1u);
                indent(depth);
                _out << "}\n";
                break;
            case ir::StatementKind::loop:
                indent(depth);
                _out << "while (true) {\n";
                emit_block(statement.body, depth + 1u);
                indent(depth);
                _out << "}\n";
                break;
            case ir::StatementKind::break_:
                indent(depth);
                _out << "break;\n";
                break;
            case ir::StatementKind::continue_:
                indent(depth);
                _out << "continue;\n";
                break;
            case ir::StatementKind::return_:
                indent(depth);
                _out << (_function.entry == ir::EntryKind::vertex ? "return runes_out;\n" : "return runes_color;\n");
                break;
            case ir::StatementKind::expression: {
                const auto &node = _function.node(statement.operands[0]);
                if (node.kind == ir::NodeKind::atomic_fetch_add) {
                    emit_atomic(node, depth);
                } else {
                    indent(depth);
                    _out << "(void)(" << expression(statement.operands[0]) << ");\n";
                }
                break;
            }
            case ir::StatementKind::barrier:
            case ir::StatementKind::shared_write:
                _error = Error{.code = ErrorCode::unsupported,
                               .message = "threadgroup operations are not valid in raster stages",
                               .location = statement.location};
                break;
            }
        }
    }
};

void emit_parameters(std::ostringstream &out, const ir::Function &function, const codegen::BindingLayout &bindings) {
    for (std::size_t i = 0; i < function.parameters.size(); ++i) {
        const auto &parameter = function.parameters[i];
        switch (parameter.kind) {
        case ir::ParameterKind::buffer:
            out << "    device ";
            if (parameter.access == ir::Access::read) {
                out << "const ";
            }
            out << msl_storage_type(parameter.element_type) << " *arg" << i << " [[buffer("
                << bindings.parameters[i].slot << ")]],\n";
            break;
        case ir::ParameterKind::uniform:
            out << "    constant " << msl_storage_type(parameter.element_type)
                << (parameter.element_type.is_aggregate() ? " *arg" : " &arg") << i << " [[buffer("
                << bindings.parameters[i].slot << ")]],\n";
            break;
        case ir::ParameterKind::texture: {
            out << "    texture2d<float, access::";
            const auto sampled = std::any_of(function.nodes.begin(), function.nodes.end(), [i](const ir::Node &node) {
                return node.kind == ir::NodeKind::texture_sample_level && node.index == i;
            });
            switch (parameter.access) {
            case ir::Access::read:
                out << (sampled ? "sample" : "read");
                break;
            case ir::Access::write:
                out << "write";
                break;
            case ir::Access::read_write:
                out << "read_write";
                break;
            }
            out << "> arg" << i << " [[texture(" << bindings.parameters[i].slot << ")]],\n";
            break;
        }
        case ir::ParameterKind::sampler:
            out << "    sampler arg" << i << " [[sampler(" << bindings.parameters[i].slot << ")]],\n";
            break;
        case ir::ParameterKind::acceleration_structure:
            // Shared IR validation and msl_binding_layout reject compute-only resources.
            break;
        }
    }
}

} // namespace

std::expected<void, Error> validate_graphics_pipeline(const ir::Function &vertex, const ir::Function &fragment,
                                                      const VertexLayout &layout) {
    if (vertex.entry != ir::EntryKind::vertex || fragment.entry != ir::EntryKind::fragment)
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "graphics pipeline requires vertex and fragment entries"});
    if (auto r = ir::validate(vertex); !r) return r;
    if (auto r = ir::validate(fragment); !r) return r;
    if (!layout.stride())
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "vertex layout stride must be positive"});
    std::map<unsigned, ir::Type> varyings;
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

std::expected<GraphicsMslArtifact, Error> compile_graphics_msl(const ir::Function &vertex, const ir::Function &fragment,
                                                               const VertexLayout &layout) {
    if (auto valid = validate_graphics_pipeline(vertex, fragment, layout); !valid)
        return std::unexpected(valid.error());
    if (ir::has_aggregate_values(vertex) || ir::has_aggregate_values(fragment)) {
        const auto lowered_vertex = ir::lower_aggregates(std::make_shared<const ir::Function>(vertex));
        const auto lowered_fragment = ir::lower_aggregates(std::make_shared<const ir::Function>(fragment));
        return compile_graphics_msl(*lowered_vertex, *lowered_fragment, layout);
    }
    auto vertex_bindings = codegen::msl_binding_layout(vertex);
    auto fragment_bindings = codegen::msl_binding_layout(fragment);
    if (!vertex_bindings) {
        return std::unexpected(vertex_bindings.error());
    }
    if (!fragment_bindings) {
        return std::unexpected(fragment_bindings.error());
    }
    const auto check_resource_limits = [](const ir::Function &function,
                                          bool vertex_stage) -> std::expected<void, Error> {
        std::size_t buffer_count = 0u;
        std::size_t texture_count = 0u;
        std::size_t sampler_count = 0u;
        for (std::size_t parameter = 0; parameter < function.parameters.size(); ++parameter) {
            const auto &argument = function.parameters[parameter];
            buffer_count += argument.kind == ir::ParameterKind::buffer || argument.kind == ir::ParameterKind::uniform;
            texture_count += argument.kind == ir::ParameterKind::texture;
            sampler_count += argument.kind == ir::ParameterKind::sampler;
            if (argument.kind != ir::ParameterKind::texture) {
                continue;
            }
            bool sampled = false;
            bool directly_read = false;
            for (const auto &node : function.nodes) {
                sampled |= node.kind == ir::NodeKind::texture_sample_level && node.index == parameter;
                directly_read |= node.kind == ir::NodeKind::texture_read && node.index == parameter;
            }
            if (sampled && (directly_read || argument.access != ir::Access::read)) {
                return std::unexpected(Error{
                    .code = ErrorCode::unsupported,
                    .message = "a v0.1 raster texture cannot mix sampling with read/write access",
                });
            }
        }
        const auto buffer_limit = vertex_stage ? 29u : 30u;
        if (buffer_count > buffer_limit || texture_count > 31u || sampler_count > 16u) {
            return std::unexpected(
                Error{.code = ErrorCode::unsupported, .message = "raster resource count exceeds Metal v0.1 limits"});
        }
        return {};
    };
    if (auto result = check_resource_limits(vertex, true); !result) {
        return std::unexpected(result.error());
    }
    if (auto result = check_resource_limits(fragment, false); !result) {
        return std::unexpected(result.error());
    }

    std::map<std::uint32_t, ir::Type> varyings;
    visit_statements(vertex, vertex.entry_block, [&](const ir::Statement &statement) {
        if (statement.kind == ir::StatementKind::set_varying)
            varyings[statement.index] = vertex.node(statement.operands[0]).type;
    });

    std::ostringstream out;
    out << "#include <metal_stdlib>\nusing namespace metal;\n\n"
           "struct RunesGraphicsParams { uint buffer_sizes[32]; };\n\n"
           "struct RunesRasterOut {\n"
           "    float4 position [[position]];\n";
    for (const auto &[location, type] : varyings) {
        out << "    " << msl_type(type) << " varying" << location << " [[user(locn" << location << ")]];\n";
    }
    out << "};\n\nvertex RunesRasterOut runes_vertex_main(\n"
           "    const device uchar *runes_vertices [[buffer(0)]],\n";
    emit_parameters(out, vertex, *vertex_bindings);
    out << "    constant RunesGraphicsParams &runes_params [[buffer(" << vertex_bindings->metadata_buffer_slot
        << ")]],\n"
        << "    uint runes_vertex_id [[vertex_id]],\n"
           "    uint runes_instance_id [[instance_id]]) {\n"
           "    RunesRasterOut runes_out{};\n";
    std::optional<Error> error;
    std::ostringstream vertex_body;
    StageGenerator vertex_generator{vertex, layout, vertex_body, error};
    out << codegen::detail::msl_private_declarations(vertex, 1u);
    vertex_generator.emit_block(vertex.entry_block, 1u);
    out << vertex_generator.declarations(1u) << codegen::detail::msl_private_initialization(vertex, 1u)
        << vertex_body.str();
    out << "    return runes_out;\n}\n\n"
           "fragment float4 runes_fragment_main(\n"
           "    RunesRasterOut runes_in [[stage_in]],\n";
    emit_parameters(out, fragment, *fragment_bindings);
    out << "    constant RunesGraphicsParams &runes_params [[buffer(" << fragment_bindings->metadata_buffer_slot
        << ")]]) {\n"
        << "    float4 runes_color{};\n";
    std::ostringstream fragment_body;
    StageGenerator fragment_generator{fragment, layout, fragment_body, error};
    out << codegen::detail::msl_private_declarations(fragment, 1u);
    fragment_generator.emit_block(fragment.entry_block, 1u);
    out << fragment_generator.declarations(1u) << codegen::detail::msl_private_initialization(fragment, 1u)
        << fragment_body.str();
    out << "    return runes_color;\n}\n";
    if (error) {
        error->generated_source = out.str();
        return std::unexpected(*error);
    }
    return GraphicsMslArtifact{out.str(), std::move(*vertex_bindings), std::move(*fragment_bindings)};
}

std::expected<std::string, Error> generate_graphics_msl(const ir::Function &vertex, const ir::Function &fragment,
                                                        const VertexLayout &layout) {
    auto artifact = compile_graphics_msl(vertex, fragment, layout);
    if (!artifact) {
        return std::unexpected(artifact.error());
    }
    return std::move(artifact->source);
}

} // namespace detail
} // namespace runes::graphics
