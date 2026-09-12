#include <runes/graphics.hpp>

#include <bit>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <sstream>

namespace runes::graphics {
namespace detail {
namespace {

[[nodiscard]] std::string msl_type(ir::Type type) {
    std::string name;
    switch (type.scalar) {
        case ir::ScalarKind::void_: return "void";
        case ir::ScalarKind::bool_: name = "bool"; break;
        case ir::ScalarKind::i32: name = "int"; break;
        case ir::ScalarKind::u32: name = "uint"; break;
        case ir::ScalarKind::f32: name = "float"; break;
    }
    if (type.lanes > 1u) { name += std::to_string(type.lanes); }
    if (type.columns > 1u) { name += 'x' + std::to_string(type.columns); }
    return name;
}

[[nodiscard]] std::string binary_symbol(ir::BinaryOp op) {
    switch (op) {
        case ir::BinaryOp::add: return "+";
        case ir::BinaryOp::subtract: return "-";
        case ir::BinaryOp::multiply: return "*";
        case ir::BinaryOp::divide: return "/";
        case ir::BinaryOp::modulo: return "%";
        case ir::BinaryOp::equal: return "==";
        case ir::BinaryOp::not_equal: return "!=";
        case ir::BinaryOp::less: return "<";
        case ir::BinaryOp::less_equal: return "<=";
        case ir::BinaryOp::greater: return ">";
        case ir::BinaryOp::greater_equal: return ">=";
        case ir::BinaryOp::bit_and: return "&";
        case ir::BinaryOp::bit_or: return "|";
        case ir::BinaryOp::bit_xor: return "^";
        case ir::BinaryOp::logical_and: return "&&";
        case ir::BinaryOp::logical_or: return "||";
    }
    return "?";
}

[[nodiscard]] std::string component(std::uint32_t index) {
    constexpr std::string_view names = "xyzw";
    return std::string{names.substr(index < 4u ? index : 0u, 1u)};
}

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

[[nodiscard]] std::optional<VertexAttributeDesc>
find_attribute(const VertexLayout &layout, std::uint32_t location) {
    for (const auto &attribute : layout.attributes()) {
        if (attribute.location == location) { return attribute; }
    }
    return std::nullopt;
}

class StageGenerator {
private:
    const ir::Function &_function;
    const VertexLayout &_layout;
    std::ostringstream &_out;
    std::optional<Error> &_error;

    void indent(std::size_t depth) {
        for (std::size_t i = 0; i < depth; ++i) { _out << "    "; }
    }

    [[nodiscard]] std::string constant(const ir::Node &node) {
        auto scalar = [&](std::uint32_t word) {
            std::ostringstream value;
            switch (node.type.scalar) {
                case ir::ScalarKind::bool_: value << (word == 0u ? "false" : "true"); break;
                case ir::ScalarKind::i32: value << std::bit_cast<std::int32_t>(word); break;
                case ir::ScalarKind::u32: value << word << 'u'; break;
                case ir::ScalarKind::f32:
                    value << "as_type<float>(0x" << std::hex << std::setw(8)
                          << std::setfill('0') << word << "u)";
                    break;
                case ir::ScalarKind::void_: value << '0'; break;
            }
            return value.str();
        };
        if (node.type.is_scalar()) { return scalar(node.immediate[0]); }
        std::ostringstream value;
        value << msl_type(node.type) << '(';
        for (std::uint32_t i = 0; i < node.type.lanes; ++i) {
            if (i != 0u) { value << ", "; }
            value << scalar(node.immediate[i]);
        }
        value << ')';
        return value.str();
    }

    [[nodiscard]] std::string expression(ir::NodeId id) {
        const auto &node = _function.node(id);
        switch (node.kind) {
            case ir::NodeKind::constant: return constant(node);
            case ir::NodeKind::local: return "v" + std::to_string(id);
            case ir::NodeKind::unary: {
                std::string op;
                switch (node.unary) {
                    case ir::UnaryOp::negate: op = "-"; break;
                    case ir::UnaryOp::logical_not: op = "!"; break;
                    case ir::UnaryOp::bit_not: op = "~"; break;
                }
                return '(' + op + expression(node.operands[0]) + ')';
            }
            case ir::NodeKind::binary:
                return '(' + expression(node.operands[0]) + ' ' +
                       binary_symbol(node.binary) + ' ' + expression(node.operands[1]) + ')';
            case ir::NodeKind::construct: {
                std::ostringstream value;
                value << msl_type(node.type) << '(';
                for (std::uint32_t i = 0; i < node.immediate[0]; ++i) {
                    if (i != 0u) { value << ", "; }
                    value << expression(node.operands[i]);
                }
                value << ')';
                return value.str();
            }
            case ir::NodeKind::extract:
                if (_function.node(node.operands[0]).type.is_matrix()) {
                    return expression(node.operands[0]) + '[' + std::to_string(node.index) + ']';
                }
                return expression(node.operands[0]) + '.' + component(node.index);
            case ir::NodeKind::stage_input:
                if (_function.entry == ir::EntryKind::fragment) {
                    return "runes_in.varying" + std::to_string(node.index);
                } else {
                    const auto attribute = find_attribute(_layout, node.index);
                    if (!attribute) {
                        _error = Error{.code = ErrorCode::invalid_binding,
                                       .message = "vertex layout is missing location " +
                                                  std::to_string(node.index),
                                       .location = node.location,
                                       .node_id = node.id};
                        return "/* missing attribute */ float4(0.0f)";
                    }
                    return "(*((const device " + msl_type(node.type) +
                           " *)(runes_vertices + runes_vertex_id * " +
                           std::to_string(_layout.stride()) + "u + " +
                           std::to_string(attribute->offset) + "u)))";
                }
            case ir::NodeKind::vertex_id: return "runes_vertex_id";
            case ir::NodeKind::instance_id: return "runes_instance_id";
            case ir::NodeKind::buffer_size:
                return "runes_params.buffer_sizes[" + std::to_string(node.index) + ']';
            case ir::NodeKind::buffer_read:
                return "arg" + std::to_string(node.index) + '[' +
                       expression(node.operands[0]) + ']';
            case ir::NodeKind::uniform_read:
                return "arg" + std::to_string(node.index);
            case ir::NodeKind::texture_size:
                return "arg" + std::to_string(node.index) +
                       (node.immediate[0] == 0u ? ".get_width()" : ".get_height()");
            case ir::NodeKind::texture_read:
                return "arg" + std::to_string(node.index) + ".read(" +
                       expression(node.operands[0]) + ')';
            case ir::NodeKind::texture_sample_level:
                return "arg" + std::to_string(node.index) + ".sample(arg" +
                       std::to_string(node.immediate[0]) + ", " +
                       expression(node.operands[0]) + ", level(" +
                       expression(node.operands[1]) + "))";
            case ir::NodeKind::private_read:
                return "private" + std::to_string(node.index) + '[' +
                       expression(node.operands[0]) + ']';
            case ir::NodeKind::cast:
                return msl_type(node.type) + '(' + expression(node.operands[0]) + ')';
            case ir::NodeKind::atomic_fetch_add:
                return "v" + std::to_string(node.id);
            case ir::NodeKind::dispatch_id:
            case ir::NodeKind::dispatch_size:
            case ir::NodeKind::thread_id:
            case ir::NodeKind::threadgroup_id:
            case ir::NodeKind::threadgroup_size:
            case ir::NodeKind::shared_read:
                _error = Error{.code = ErrorCode::unsupported,
                               .message = "node is not supported in a raster stage",
                               .location = node.location,
                               .node_id = node.id};
                return "/* unsupported */ 0";
        }
        return "0";
    }

    void emit_atomic(const ir::Node &node, std::size_t depth) {
        indent(depth);
        const auto type = node.type.scalar == ir::ScalarKind::i32
                              ? "atomic_int" : "atomic_uint";
        _out << "auto v" << node.id
             << " = atomic_fetch_add_explicit((device " << type << " *)(arg"
             << node.index << " + " << expression(node.operands[0]) << "), "
             << expression(node.operands[1])
             << ", memory_order_relaxed);\n";
    }

public:
    StageGenerator(const ir::Function &function, const VertexLayout &layout,
                   std::ostringstream &out, std::optional<Error> &error)
        : _function{function}, _layout{layout}, _out{out}, _error{error} {}

    void emit_block(ir::BlockId block, std::size_t depth) {
        for (const auto &statement : _function.block(block).statements) {
            if (!statement.location.file.empty()) {
                indent(depth);
                _out << "// " << statement.location.file << ':'
                     << statement.location.line << '\n';
            }
            switch (statement.kind) {
                case ir::StatementKind::declare_local:
                    indent(depth);
                    _out << msl_type(_function.node(statement.operands[0]).type)
                         << " v" << statement.operands[0];
                    if (statement.operands[1] == ir::invalid_node) {
                        _out << "{}";
                    } else {
                        _out << " = " << expression(statement.operands[1]);
                    }
                    _out << ";\n";
                    break;
                case ir::StatementKind::assign_local:
                    indent(depth);
                    _out << "v" << statement.operands[0] << " = "
                         << expression(statement.operands[1]) << ";\n";
                    break;
                case ir::StatementKind::buffer_write:
                    indent(depth);
                    _out << "arg" << statement.index << '['
                         << expression(statement.operands[0]) << "] = "
                         << expression(statement.operands[1]) << ";\n";
                    break;
                case ir::StatementKind::texture_write:
                    indent(depth);
                    _out << "arg" << statement.index << ".write("
                         << expression(statement.operands[1]) << ", "
                         << expression(statement.operands[0]) << ");\n";
                    break;
                case ir::StatementKind::private_write:
                    indent(depth);
                    _out << "private" << statement.index << '['
                         << expression(statement.operands[0]) << "] = "
                         << expression(statement.operands[1]) << ";\n";
                    break;
                case ir::StatementKind::set_position:
                    indent(depth);
                    _out << "runes_out.position = "
                         << expression(statement.operands[0]) << ";\n";
                    break;
                case ir::StatementKind::set_varying:
                    indent(depth);
                    _out << "runes_out.varying" << statement.index << " = "
                         << expression(statement.operands[0]) << ";\n";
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
                    indent(depth);
                    _out << "for (uint v" << statement.operands[0] << " = "
                         << expression(statement.operands[1]) << "; v"
                         << statement.operands[0] << " < "
                         << expression(statement.operands[2]) << "; v"
                         << statement.operands[0] << " += "
                         << expression(statement.operands[3]) << ") {\n";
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
                    indent(depth); _out << "break;\n"; break;
                case ir::StatementKind::continue_:
                    indent(depth); _out << "continue;\n"; break;
                case ir::StatementKind::return_:
                    indent(depth);
                    _out << (_function.entry == ir::EntryKind::vertex
                                 ? "return runes_out;\n" : "return runes_color;\n");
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

void emit_parameters(std::ostringstream &out, const ir::Function &function,
                     const codegen::BindingLayout &bindings) {
    for (std::size_t i = 0; i < function.parameters.size(); ++i) {
        const auto &parameter = function.parameters[i];
        switch (parameter.kind) {
            case ir::ParameterKind::buffer:
                out << "    device ";
                if (parameter.access == ir::Access::read) { out << "const "; }
                out << msl_type(parameter.element_type) << " *arg" << i
                    << " [[buffer(" << bindings.parameters[i].slot
                    << ")]],\n";
                break;
            case ir::ParameterKind::uniform:
                out << "    constant " << msl_type(parameter.element_type)
                    << " &arg" << i << " [[buffer("
                    << bindings.parameters[i].slot << ")]],\n";
                break;
            case ir::ParameterKind::texture: {
                out << "    texture2d<float, access::";
                const auto sampled = std::any_of(
                    function.nodes.begin(), function.nodes.end(),
                    [i](const ir::Node &node) {
                        return node.kind == ir::NodeKind::texture_sample_level &&
                               node.index == i;
                    });
                switch (parameter.access) {
                    case ir::Access::read: out << (sampled ? "sample" : "read"); break;
                    case ir::Access::write: out << "write"; break;
                    case ir::Access::read_write: out << "read_write"; break;
                }
                out << "> arg" << i << " [[texture(" << bindings.parameters[i].slot
                    << ")]],\n";
                break;
            }
            case ir::ParameterKind::sampler:
                out << "    sampler arg" << i << " [[sampler("
                    << bindings.parameters[i].slot << ")]],\n";
                break;
        }
    }
}

} // namespace

std::expected<GraphicsMslArtifact, Error>
compile_graphics_msl(const ir::Function &vertex,
                      const ir::Function &fragment,
                      const VertexLayout &layout) {
    if (vertex.entry != ir::EntryKind::vertex ||
        fragment.entry != ir::EntryKind::fragment) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "graphics pipeline requires vertex and fragment entries"});
    }
    if (auto valid = ir::validate(vertex); !valid) {
        return std::unexpected(valid.error());
    }
    if (auto valid = ir::validate(fragment); !valid) {
        return std::unexpected(valid.error());
    }
    auto vertex_bindings = codegen::msl_binding_layout(vertex);
    auto fragment_bindings = codegen::msl_binding_layout(fragment);
    if (!vertex_bindings) { return std::unexpected(vertex_bindings.error()); }
    if (!fragment_bindings) { return std::unexpected(fragment_bindings.error()); }
    if (layout.stride() == 0u) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "vertex layout stride must be positive"});
    }
    const auto check_resource_limits = [](const ir::Function &function, bool vertex_stage)
        -> std::expected<void, Error> {
        std::size_t buffer_count = 0u;
        std::size_t texture_count = 0u;
        std::size_t sampler_count = 0u;
        for (std::size_t parameter = 0; parameter < function.parameters.size(); ++parameter) {
            const auto &argument = function.parameters[parameter];
            buffer_count += argument.kind == ir::ParameterKind::buffer ||
                            argument.kind == ir::ParameterKind::uniform;
            texture_count += argument.kind == ir::ParameterKind::texture;
            sampler_count += argument.kind == ir::ParameterKind::sampler;
            if (argument.kind != ir::ParameterKind::texture) { continue; }
            bool sampled = false;
            bool directly_read = false;
            for (const auto &node : function.nodes) {
                sampled |= node.kind == ir::NodeKind::texture_sample_level &&
                           node.index == parameter;
                directly_read |= node.kind == ir::NodeKind::texture_read &&
                                 node.index == parameter;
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
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "raster resource count exceeds Metal v0.1 limits"});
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
    bool writes_position = false;
    visit_statements(vertex, vertex.entry_block, [&](const ir::Statement &statement) {
        if (statement.kind == ir::StatementKind::set_position) {
            writes_position = true;
        }
        if (statement.kind == ir::StatementKind::set_varying) {
            varyings[statement.index] = vertex.node(statement.operands[0]).type;
        }
    });
    bool writes_color = false;
    visit_statements(fragment, fragment.entry_block, [&](const ir::Statement &statement) {
        if (statement.kind == ir::StatementKind::set_color && statement.index == 0u) {
            writes_color = true;
        }
    });
    if (!writes_position || !writes_color) {
        return std::unexpected(Error{
            .code = ErrorCode::invalid_program,
            .message = !writes_position
                           ? "vertex shader never writes Position"
                           : "fragment shader never writes color attachment 0",
        });
    }

    for (std::size_t i = 0; i < layout.attributes().size(); ++i) {
        for (std::size_t j = i + 1u; j < layout.attributes().size(); ++j) {
            if (layout.attributes()[i].location == layout.attributes()[j].location) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                             .message = "vertex layout contains a duplicate location"});
            }
        }
    }
    for (const auto &node : fragment.nodes) {
        if (node.kind != ir::NodeKind::stage_input) { continue; }
        const auto found = varyings.find(node.index);
        if (found == varyings.end() || found->second != node.type) {
            return std::unexpected(Error{
                .code = ErrorCode::type_mismatch,
                .message = "fragment varying location " + std::to_string(node.index) +
                           " is not produced with the same type by the vertex stage",
                .location = node.location,
                .node_id = node.id,
            });
        }
    }

    for (const auto &node : vertex.nodes) {
        if (node.kind != ir::NodeKind::stage_input) { continue; }
        const auto attribute = find_attribute(layout, node.index);
        if (!attribute || attribute->type != node.type) {
            return std::unexpected(Error{
                .code = ErrorCode::type_mismatch,
                .message = "vertex layout does not match attribute location " +
                           std::to_string(node.index),
                .location = node.location,
                .node_id = node.id,
            });
        }
        if (attribute->offset + attribute->type.size_bytes() > layout.stride()) {
            return std::unexpected(Error{
                .code = ErrorCode::invalid_binding,
                .message = "vertex attribute exceeds the declared stride",
                .location = node.location,
                .node_id = node.id,
            });
        }
    }

    std::ostringstream out;
    out << "#include <metal_stdlib>\nusing namespace metal;\n\n"
           "struct RunesGraphicsParams { uint buffer_sizes[32]; };\n\n"
           "struct RunesRasterOut {\n"
           "    float4 position [[position]];\n";
    for (const auto &[location, type] : varyings) {
        out << "    " << msl_type(type) << " varying" << location
            << " [[user(locn" << location << ")]];\n";
    }
    out << "};\n\nvertex RunesRasterOut runes_vertex_main(\n"
           "    const device uchar *runes_vertices [[buffer(0)]],\n";
    emit_parameters(out, vertex, *vertex_bindings);
    out << "    constant RunesGraphicsParams &runes_params [[buffer(" << vertex_bindings->metadata_buffer_slot << ")]],\n" <<
           "    uint runes_vertex_id [[vertex_id]],\n"
           "    uint runes_instance_id [[instance_id]]) {\n"
           "    RunesRasterOut runes_out{};\n";
    std::optional<Error> error;
    StageGenerator vertex_generator{vertex, layout, out, error};
    for (std::size_t i = 0; i < vertex.private_allocations.size(); ++i) {
        const auto &allocation = vertex.private_allocations[i];
        out << "    thread " << msl_type(allocation.element_type) << " private"
            << i << '[' << allocation.count << "]{};\n";
    }
    vertex_generator.emit_block(vertex.entry_block, 1u);
    out << "    return runes_out;\n}\n\n"
           "fragment float4 runes_fragment_main(\n"
           "    RunesRasterOut runes_in [[stage_in]],\n";
    emit_parameters(out, fragment, *fragment_bindings);
    out << "    constant RunesGraphicsParams &runes_params [[buffer(" << fragment_bindings->metadata_buffer_slot << ")]]) {\n" <<
           "    float4 runes_color{};\n";
    StageGenerator fragment_generator{fragment, layout, out, error};
    for (std::size_t i = 0; i < fragment.private_allocations.size(); ++i) {
        const auto &allocation = fragment.private_allocations[i];
        out << "    thread " << msl_type(allocation.element_type) << " private"
            << i << '[' << allocation.count << "]{};\n";
    }
    fragment_generator.emit_block(fragment.entry_block, 1u);
    out << "    return runes_color;\n}\n";
    if (error) {
        error->generated_source = out.str();
        return std::unexpected(*error);
    }
    return GraphicsMslArtifact{out.str(), std::move(*vertex_bindings), std::move(*fragment_bindings)};
}

std::expected<std::string, Error> generate_graphics_msl(
    const ir::Function &vertex, const ir::Function &fragment, const VertexLayout &layout) {
    auto artifact = compile_graphics_msl(vertex, fragment, layout);
    if (!artifact) { return std::unexpected(artifact.error()); }
    return std::move(artifact->source);
}

std::vector<runes::detail::ResourceUsage> draw_resource_usages(const DrawCommand &command) {
    std::vector<runes::detail::ResourceUsage> usages;
    auto add = [&](std::shared_ptr<runes::detail::ResourceState> resource, ir::Access access) {
        auto found = std::find_if(usages.begin(), usages.end(),
                                 [&](const auto &other) { return other.resource == resource; });
        if (found == usages.end()) {
            usages.push_back({std::move(resource), access, runes::detail::PipelineStage::graphics});
        } else if (found->access != access) { found->access = ir::Access::read_write; }
    };
    add(command.vertices->storage, ir::Access::read);
    add(command.indices->storage, ir::Access::read);
    add(command.color, ir::Access::write);
    if (command.depth) { add(command.depth->storage, ir::Access::write); }
    auto stage = [&](const ir::Function &function, const auto &bindings) {
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            const auto &b = bindings[i];
            auto access = function.parameters[i].access;
            if (b.buffer) { add(b.buffer, access); }
            if (b.texture) { add(b.texture, access); }
            if (b.sampler) { add(b.sampler, ir::Access::read); }
        }
    };
    stage(*command.pipeline->vertex, command.vertex_resources);
    stage(*command.pipeline->fragment, command.fragment_resources);
    return usages;
}

} // namespace detail

namespace {

[[nodiscard]] std::expected<void, Error>
validate_resources(const ir::Function &function,
                   const std::vector<runes::detail::ResourceBinding> &bindings,
                   std::string_view stage) {
    if (bindings.size() != function.parameters.size()) {
        return std::unexpected(Error{
            .code = ErrorCode::invalid_binding,
            .message = std::string{stage} + " resource count does not match its contract",
        });
    }
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        const auto &parameter = function.parameters[i];
        const auto &binding = bindings[i];
        if (parameter.kind != binding.kind) {
            return std::unexpected(Error{
                .code = ErrorCode::invalid_binding,
                .message = std::string{stage} + " resource kind mismatch at slot " +
                           std::to_string(i),
            });
        }
        if ((parameter.kind == ir::ParameterKind::buffer ||
             parameter.kind == ir::ParameterKind::uniform) &&
            (!binding.buffer || binding.buffer->type != parameter.element_type)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = std::string{stage} +
                                                    " buffer type mismatch"});
        }
        if (parameter.kind == ir::ParameterKind::texture &&
            (!binding.texture || binding.texture->type != parameter.element_type)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = std::string{stage} +
                                                    " texture type mismatch"});
        }
        if (parameter.kind == ir::ParameterKind::sampler && !binding.sampler) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = std::string{stage} +
                                                    " sampler is empty"});
        }
    }
    return {};
}

} // namespace

std::expected<void, Error>
RenderEncoder::begin_pass(RenderTarget &target, RenderPassDesc descriptor,
                          DepthTarget *depth) {
    if (_finished) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "render encoder was already submitted"});
    }
    if (_target != nullptr) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "a render pass is already active"});
    }
    if (target.width() == 0u || target.height() == 0u) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "render target must have positive extent"});
    }
    if (depth != nullptr &&
        (depth->width() != target.width() || depth->height() != target.height())) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "depth and color target extents differ"});
    }
    _target = &target;
    _depth = depth;
    _pass = descriptor;
    _viewport = Viewport{.width = static_cast<double>(target.width()),
                         .height = static_cast<double>(target.height())};
    _scissor = ScissorRect{.width = target.width(), .height = target.height()};
    _first_in_pass = true;
    return {};
}

std::expected<void, Error> RenderEncoder::set_viewport(Viewport viewport) {
    if (_target == nullptr) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "set_viewport requires an active render pass"});
    }
    if (!std::isfinite(viewport.x) || !std::isfinite(viewport.y) ||
        !std::isfinite(viewport.width) || !std::isfinite(viewport.height) ||
        !std::isfinite(viewport.near_depth) || !std::isfinite(viewport.far_depth) ||
        viewport.width <= 0.0 || viewport.height <= 0.0 ||
        viewport.near_depth < 0.0 || viewport.far_depth > 1.0 ||
        viewport.near_depth > viewport.far_depth) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "viewport is invalid"});
    }
    _viewport = viewport;
    return {};
}

std::expected<void, Error> RenderEncoder::set_scissor(ScissorRect scissor) {
    if (_target == nullptr) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "set_scissor requires an active render pass"});
    }
    if (scissor.width == 0u || scissor.height == 0u ||
        static_cast<std::uint64_t>(scissor.x) + scissor.width > _target->width() ||
        static_cast<std::uint64_t>(scissor.y) + scissor.height > _target->height()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "scissor rectangle exceeds the render target"});
    }
    _scissor = scissor;
    return {};
}

std::expected<void, Error>
RenderEncoder::draw_indexed(BoundDraw draw, std::uint32_t index_count,
                            std::uint32_t first_index,
                            std::uint32_t instance_count) {
    if (_target == nullptr) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "draw requires an active render pass"});
    }
    if (!draw._pipeline || !draw._vertices || !draw._indices) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "draw has an empty pipeline or geometry buffer"});
    }
    if (index_count == 0u || instance_count == 0u ||
        static_cast<std::uint64_t>(first_index) + index_count > draw._indices->count) {
        return std::unexpected(Error{.code = ErrorCode::out_of_bounds,
                                     .message = "indexed draw range is invalid"});
    }
    // Index buffers are immutable. Their maximum validates every subrange at once
    // when the entire buffer fits; otherwise inspect only the requested subrange.
    if (draw._indices->max_index >= draw._vertices->count) {
        const auto index_size = draw._indices->type == detail::IndexType::u16
                                    ? sizeof(std::uint16_t) : sizeof(std::uint32_t);
        for (std::size_t i = 0; i < index_count; ++i) {
            std::uint32_t vertex_index = 0u;
            const auto byte_offset = (static_cast<std::size_t>(first_index) + i) * index_size;
            if (draw._indices->type == detail::IndexType::u16) {
                std::uint16_t value = 0u;
                std::memcpy(&value, draw._indices->bytes.data() + byte_offset, sizeof(value));
                vertex_index = value;
            } else {
                std::memcpy(&vertex_index, draw._indices->bytes.data() + byte_offset,
                            sizeof(vertex_index));
            }
            if (vertex_index >= draw._vertices->count) {
                return std::unexpected(Error{
                    .code = ErrorCode::out_of_bounds,
                    .message = "index buffer references a vertex outside the vertex buffer",
                });
            }
        }
    }
    if (draw._pipeline->descriptor.depth.enabled && _depth == nullptr) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "depth-enabled pipeline requires a depth target"});
    }
    if (auto valid = validate_resources(*draw._pipeline->vertex,
                                        draw._vertex_resources, "vertex"); !valid) {
        return valid;
    }
    if (auto valid = validate_resources(*draw._pipeline->fragment,
                                        draw._fragment_resources, "fragment"); !valid) {
        return valid;
    }
    auto color_binding = _target->_texture.binding();
    const auto aliases_color_target = [&](const auto &bindings) {
        return std::any_of(bindings.begin(), bindings.end(), [&](const auto &binding) {
            return binding.texture != nullptr &&
                   binding.texture == color_binding.texture;
        });
    };
    if (aliases_color_target(draw._vertex_resources) ||
        aliases_color_target(draw._fragment_resources)) {
        return std::unexpected(Error{
            .code = ErrorCode::invalid_control_flow,
            .message = "an active color attachment cannot also be a shader texture resource",
        });
    }
    _commands.emplace_back(detail::DrawCommand{
        .pipeline = std::move(draw._pipeline),
        .vertices = std::move(draw._vertices),
        .indices = std::move(draw._indices),
        .vertex_resources = std::move(draw._vertex_resources),
        .fragment_resources = std::move(draw._fragment_resources),
        .color = std::move(color_binding.texture),
        .depth = _depth == nullptr ? nullptr : _depth->_state,
        .pass = _pass,
        .viewport = _viewport,
        .scissor = _scissor,
        .index_count = index_count,
        .first_index = first_index,
        .instance_count = instance_count,
        .first_in_pass = _first_in_pass,
    });
    _usages.push_back(detail::draw_resource_usages(_commands.back()));
    _first_in_pass = false;
    return {};
}

std::expected<void, Error> RenderEncoder::end_pass() {
    if (_target == nullptr) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "no render pass is active"});
    }
    _target = nullptr;
    _depth = nullptr;
    return {};
}


std::expected<void, Error> Device::append(CommandEncoder &commands, RenderEncoder encoder) const {
    if (!_impl) {
        return std::unexpected(Error{.code = ErrorCode::backend_unavailable, .message = "invalid graphics device"});
    }
    if (encoder._target != nullptr || encoder._commands.empty() || encoder._finished) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "render encoder must contain commands and have no active pass"});
    }
    std::vector<std::shared_ptr<runes::detail::ExtensionCommand>> encoded;
    for (auto &draw : encoder._commands) {
        auto command = _impl->encode(std::move(draw));
        if (!command) { return std::unexpected(command.error()); }
        if (auto result = (*command)->validate(compute_device().id()); !result) { return result; }
        encoded.push_back(std::move(*command));
    }
    for (auto &command : encoded) {
        if (auto result = commands.append_extension(std::move(command)); !result) { return result; }
    }
    return {};
}

std::expected<Submission, Error> Device::submit(RenderEncoder encoder) const {
    auto stream = compute_device().default_stream();
    if (!stream) { return std::unexpected(stream.error()); }
    return submit(*stream, std::move(encoder));
}

std::expected<Submission, Error> Device::submit(const Stream &stream, RenderEncoder encoder) const {
    if (stream.device_id() == 0 || stream.device_id() != compute_device().id()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "graphics stream belongs to a different device"});
    }
    CommandEncoder commands;
    if (auto result = append(commands, std::move(encoder)); !result) { return std::unexpected(result.error()); }
    return stream.submit(std::move(commands));
}

#if !defined(RUNES_GRAPHICS_METAL)
std::expected<Device, Error> create_device() {
    return std::unexpected(Error{.code = ErrorCode::backend_unavailable,
                                 .message = "no graphics backend was built"});
}
std::expected<Device, Error> create_device(const runes::Device &) {
    return std::unexpected(Error{.code = ErrorCode::backend_unavailable,
                                 .message = "no graphics backend was built"});
}
#endif

} // namespace runes::graphics
