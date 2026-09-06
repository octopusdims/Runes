#include <runes/codegen/msl.hpp>

#include <algorithm>
#include <bit>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string_view>

namespace runes::codegen {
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

[[nodiscard]] std::string component_name(std::uint32_t component) {
    constexpr std::string_view names = "xyzw";
    return std::string{names.substr(component < 4u ? component : 0u, 1u)};
}

class Generator {
private:
    const ir::Function &_function;
    const BindingLayout &_layout;
    std::ostringstream _out;
    std::optional<Error> _error;

    void indent(std::size_t depth) {
        for (std::size_t i = 0; i < depth; ++i) { _out << "    "; }
    }

    void source_comment(const SourceLocation &location, std::size_t depth) {
        if (location.file.empty()) { return; }
        indent(depth);
        _out << "// " << location.file << ':' << location.line << '\n';
    }

    [[nodiscard]] std::string constant(const ir::Node &node) {
        auto scalar = [&](std::uint32_t word) {
            std::ostringstream value;
            switch (node.type.scalar) {
                case ir::ScalarKind::bool_: value << (word != 0u ? "true" : "false"); break;
                case ir::ScalarKind::i32:
                    value << std::bit_cast<std::int32_t>(word); break;
                case ir::ScalarKind::u32: value << word << 'u'; break;
                case ir::ScalarKind::f32:
                    value << "as_type<float>(0x" << std::hex << std::setw(8)
                          << std::setfill('0') << word << "u)";
                    break;
                case ir::ScalarKind::void_: value << "0"; break;
            }
            return value.str();
        };
        if (node.type.lanes == 1u) { return scalar(node.immediate[0]); }
        std::ostringstream value;
        value << msl_type(node.type) << '(';
        for (std::uint8_t i = 0; i < node.type.lanes; ++i) {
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
            case ir::NodeKind::local: return "v" + std::to_string(node.id);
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
                return expression(node.operands[0]) + '.' + component_name(node.index);
            case ir::NodeKind::dispatch_id:
                return "runes_dispatch_id." + component_name(node.index);
            case ir::NodeKind::dispatch_size:
                return "runes_params.dispatch_size." + component_name(node.index);
            case ir::NodeKind::thread_id:
                return "runes_thread_id." + component_name(node.index);
            case ir::NodeKind::threadgroup_id:
                return "runes_threadgroup_id." + component_name(node.index);
            case ir::NodeKind::threadgroup_size:
                return "runes_threadgroup_size." + component_name(node.index);
            case ir::NodeKind::stage_input:
            case ir::NodeKind::vertex_id:
            case ir::NodeKind::instance_id:
                _error = Error{.code = ErrorCode::unsupported,
                               .message = "graphics IR node reached the compute MSL generator",
                               .location = node.location,
                               .node_id = node.id};
                return "/* graphics-only */ 0";
            case ir::NodeKind::buffer_size:
                return "runes_params.buffer_sizes[" + std::to_string(node.index) + "]";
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
            case ir::NodeKind::shared_read:
                return "shared" + std::to_string(node.index) + '[' +
                       expression(node.operands[0]) + ']';
            case ir::NodeKind::atomic_fetch_add:
                return "v" + std::to_string(node.id);
            case ir::NodeKind::cast:
                return msl_type(node.type) + '(' + expression(node.operands[0]) + ')';
        }
        return "0";
    }

    void emit_atomic(const ir::Node &node, std::size_t depth) {
        const auto atomic_type = node.type.scalar == ir::ScalarKind::i32
                                     ? "atomic_int"
                                     : "atomic_uint";
        indent(depth);
        _out << "auto v" << node.id << " = atomic_fetch_add_explicit((device "
             << atomic_type << " *)(arg" << node.index << " + "
             << expression(node.operands[0]) << "), "
             << expression(node.operands[1]) << ", memory_order_relaxed);\n";
    }

    void emit_block(ir::BlockId id, std::size_t depth) {
        for (const auto &statement : _function.block(id).statements) {
            source_comment(statement.location, depth);
            switch (statement.kind) {
                case ir::StatementKind::declare_local:
                    indent(depth);
                    _out << msl_type(_function.node(statement.operands[0]).type)
                         << " v" << statement.operands[0];
                    if (statement.operands[1] != ir::invalid_node) {
                        _out << " = " << expression(statement.operands[1]);
                    } else {
                        _out << "{}";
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
                case ir::StatementKind::shared_write:
                    indent(depth);
                    _out << "shared" << statement.index << '['
                         << expression(statement.operands[0]) << "] = "
                         << expression(statement.operands[1]) << ";\n";
                    break;
                case ir::StatementKind::set_position:
                case ir::StatementKind::set_varying:
                case ir::StatementKind::set_color:
                    _error = Error{.code = ErrorCode::unsupported,
                                   .message = "graphics statement reached the compute MSL generator",
                                   .location = statement.location};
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
                    _out << "return";
                    if (statement.operands[0] != ir::invalid_node) {
                        _out << ' ' << expression(statement.operands[0]);
                    }
                    _out << ";\n";
                    break;
                case ir::StatementKind::barrier:
                    indent(depth);
                    _out << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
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
            }
        }
    }

public:
    Generator(const ir::Function &function, const BindingLayout &layout)
        : _function{function}, _layout{layout} {}

    [[nodiscard]] std::expected<std::string, Error> run() {
        _out << "#include <metal_stdlib>\n"
                "using namespace metal;\n\n";
        const auto count = std::max<std::size_t>(1u, _function.parameters.size());
        _out << "struct RunesParams {\n"
                "    uint3 dispatch_size;\n"
                "    uint buffer_sizes[" << count << "];\n"
                "};\n\n";
        _out << "kernel void " << _function.name << "(\n";
        for (std::size_t i = 0; i < _function.parameters.size(); ++i) {
            const auto &parameter = _function.parameters[i];
            switch (parameter.kind) {
                case ir::ParameterKind::buffer:
                    _out << "    device ";
                    if (parameter.access == ir::Access::read) { _out << "const "; }
                    _out << msl_type(parameter.element_type) << " *arg" << i
                         << " [[buffer(" << _layout.parameters[i].slot << ")]],\n";
                    break;
                case ir::ParameterKind::uniform:
                    _out << "    constant " << msl_type(parameter.element_type)
                         << " &arg" << i << " [[buffer("
                         << _layout.parameters[i].slot << ")]],\n";
                    break;
                case ir::ParameterKind::texture: {
                    _out << "    texture2d<float, access::";
                    const auto sampled = std::any_of(
                        _function.nodes.begin(), _function.nodes.end(),
                        [i](const ir::Node &node) {
                            return node.kind == ir::NodeKind::texture_sample_level &&
                                   node.index == i;
                        });
                    switch (parameter.access) {
                        case ir::Access::read: _out << (sampled ? "sample" : "read"); break;
                        case ir::Access::write: _out << "write"; break;
                        case ir::Access::read_write: _out << "read_write"; break;
                    }
                    _out << "> arg" << i << " [[texture("
                         << _layout.parameters[i].slot << ")]],\n";
                    break;
                }
                case ir::ParameterKind::sampler:
                    _out << "    sampler arg" << i << " [[sampler("
                         << _layout.parameters[i].slot << ")]],\n";
                    break;
            }
        }
        _out << "    constant RunesParams &runes_params [[buffer("
             << _layout.metadata_buffer_slot << ")]],\n"
                "    uint3 runes_dispatch_id [[thread_position_in_grid]],\n"
                "    uint3 runes_thread_id [[thread_position_in_threadgroup]],\n"
                "    uint3 runes_threadgroup_id [[threadgroup_position_in_grid]],\n"
                "    uint3 runes_threadgroup_size [[threads_per_threadgroup]]) {\n";
        for (std::size_t i = 0; i < _function.private_allocations.size(); ++i) {
            const auto &allocation = _function.private_allocations[i];
            indent(1);
            _out << "thread " << msl_type(allocation.element_type)
                 << " private" << i << '[' << allocation.count << "]{};\n";
        }
        for (std::size_t i = 0; i < _function.shared_allocations.size(); ++i) {
            const auto &allocation = _function.shared_allocations[i];
            indent(1);
            _out << "threadgroup " << msl_type(allocation.element_type)
                 << " shared" << i << '[' << allocation.count << "];\n";
        }
        emit_block(_function.entry_block, 1u);
        _out << "}\n";
        if (_error) { return std::unexpected(*_error); }
        return _out.str();
    }
};

} // namespace

std::expected<BindingLayout, Error> msl_binding_layout(const ir::Function &function) {
    BindingLayout layout;
    std::uint32_t buffer = function.entry == ir::EntryKind::vertex ? 1u : 0u;
    std::uint32_t texture = 0;
    std::uint32_t sampler = 0;
    for (const auto &parameter : function.parameters) {
        auto &slot = parameter.kind == ir::ParameterKind::texture ? texture
                   : parameter.kind == ir::ParameterKind::sampler ? sampler : buffer;
        layout.parameters.push_back({parameter.kind, slot++});
    }
    layout.metadata_buffer_slot = function.entry == ir::EntryKind::compute ? buffer : 30;
    if (buffer > (function.entry == ir::EntryKind::compute ? 29u : 30u) ||
        texture > 31u || sampler > 16u ||
        (function.entry != ir::EntryKind::compute && function.parameters.size() > 32u)) {
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "shader resource count exceeds Metal binding limits"});
    }
    return layout;
}

std::expected<MslArtifact, Error> compile_msl(const ir::Function &function) {
    if (function.entry != ir::EntryKind::compute) {
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "this MSL entry generator currently accepts compute kernels"});
    }
    if (auto result = ir::validate(function); !result) {
        return std::unexpected(result.error());
    }
    for (std::size_t parameter = 0; parameter < function.parameters.size(); ++parameter) {
        if (function.parameters[parameter].kind != ir::ParameterKind::texture) { continue; }
        bool sampled = false;
        bool directly_read = false;
        for (const auto &node : function.nodes) {
            sampled |= node.kind == ir::NodeKind::texture_sample_level &&
                       node.index == parameter;
            directly_read |= node.kind == ir::NodeKind::texture_read &&
                             node.index == parameter;
        }
        if (sampled && (directly_read ||
                        function.parameters[parameter].access != ir::Access::read)) {
            return std::unexpected(Error{
                .code = ErrorCode::unsupported,
                .message = "a v0.1 texture parameter cannot mix sampling with read/write access",
            });
        }
    }
    auto layout = msl_binding_layout(function);
    if (!layout) { return std::unexpected(layout.error()); }
    auto source = Generator{function, *layout}.run();
    if (!source) { return std::unexpected(source.error()); }
    return MslArtifact{std::move(*source), std::move(*layout)};
}

std::expected<std::string, Error> generate_msl(const ir::Function &function) {
    auto artifact = compile_msl(function);
    if (!artifact) { return std::unexpected(artifact.error()); }
    return std::move(artifact->source);
}

} // namespace runes::codegen
