#include <runes/codegen/msl.hpp>
#include <runes/ir/passes/aggregate.hpp>
#include "msl_expression.hpp"
#include "dispatch_values.hpp"
#include "msl_ray.hpp"
#include "tile_matmul.hpp"
#include "msl_loop_outlining.hpp"
#include "texture_usage.hpp"

#include <algorithm>
#include <optional>
#include <span>
#include <sstream>
#include <string_view>

namespace runes::codegen {
namespace {

using detail::msl_type;
using detail::msl_storage_type;
using detail::msl_texture_access_name;

class Generator {
  private:
    const ir::Function &_function;
    const BindingLayout &_layout;
    std::span<const detail::TextureUsage> _textures;
    std::ostringstream _out;
    std::optional<Error> _error;
    detail::MslExpressions _expressions;
    detail::MslLocals _locals{_function};
    std::vector<ir::NodeId> _closest_traces;
    bool _uses_closest{false};
    bool _uses_occluded{false};
    bool _uses_float_atomic_add{false};
    detail::TileMatrixStorage _matrices;
    MslOptions _options;
    const ir::Statement *_only_statement{};
    std::vector<detail::MslLoopOutline> _outlines;

    // An argument buffer stores pointers to uniforms. Once unpacked, the
    // same resource declaration works for both entry paths and all helpers.
    std::string resource_declaration(std::size_t i, bool indirect = false) const {
        const auto &p = _function.parameters[i];
        const auto name = "arg" + std::to_string(i);
        switch (p.kind) {
        case ParameterKind::buffer:
            return std::string{"device "} + (p.access == ResourceAccess::read ? "const " : "") +
                   msl_storage_type(p.element_type) + " *" + name;
        case ParameterKind::uniform:
            return "constant " + msl_storage_type(p.element_type) +
                   (indirect || p.element_type.is_aggregate() ? " *" : " &") + name;
        case ParameterKind::texture:
            if (p.texture_count) {
                const auto table = detail::msl_texture_table_type(p.texture_count);
                return indirect ? table + " " + name : "constant " + table + " &" + name;
            }
            return std::string{"texture2d<float, access::"} + msl_texture_access_name(p.access, _textures[i].sampled) +
                   "> " + name;
        case ParameterKind::sampler:
            return "sampler " + name;
        case ParameterKind::acceleration_structure:
            return "RunesAccelArgument " + name;
        case ParameterKind::value:
            break; // Packed in RunesParams.
        }
        return {};
    }

    std::string callable_arguments(const ir::DeviceFunction &fn, const ir::CallSite *site = nullptr) {
        std::string result;
        const auto add = [&](std::string value) {
            if (!result.empty()) result += ", ";
            result += std::move(value);
        };
        // Value arguments are evaluated before entry. Inout and result
        // arguments are distinct caller locals after alias specialization.
        for (std::size_t i = 0; i < fn.parameters.size(); ++i) {
            const bool by_value = i < fn.value_count;
            if (site) {
                const auto id = site->arguments[i];
                add(by_value ? expression(id) : "v" + std::to_string(id));
            } else {
                const auto id = fn.parameters[i];
                const auto type = msl_type(_function.node(id).type);
                add((by_value ? type + " v" : "thread " + type + " &v") + std::to_string(id));
            }
        }
        for (const auto index : fn.resources) {
            if (_function.parameters[index].kind != ParameterKind::value)
                add(site ? "arg" + std::to_string(index) : resource_declaration(index));
        }
        if (!fn.resources.empty()) add(site ? "runes_params" : "constant RunesParams &runes_params");
        return result;
    }

    std::string callable_helpers() {
        const auto &functions = _function.module.functions;
        std::string result;
        // Validation guarantees nested callees precede their callers.
        for (std::size_t i = 0; i < functions.size(); ++i) {
            Generator helper{_function, _layout, _options, _textures};
            helper.emit_block(functions[i].entry_block, 1u);
            if (helper._error) {
                _error = std::move(helper._error);
                return {};
            }
            _uses_float_atomic_add |= helper._uses_float_atomic_add;
            _uses_closest |= helper._uses_closest;
            _uses_occluded |= helper._uses_occluded;
            result += "__attribute__((noinline)) void runes_callable_" + std::to_string(i) + "(" +
                      callable_arguments(functions[i]) + ") {\n";
            result += helper._locals.declarations(1u) + helper.trace_declarations() +
                      helper._expressions.declarations(1u);
            // Direct IR may reuse an initialized local as an output target.
            // Reset output-only parameters after value arguments are evaluated.
            const auto &fn = functions[i];
            for (std::size_t p = fn.value_count + fn.reference_count; p < fn.parameters.size(); ++p) {
                const auto id = fn.parameters[p];
                result += "    v" + std::to_string(id) + " = " + msl_type(_function.node(id).type) + "{};\n";
            }
            result.append(helper._out.view());
            result += "}\n\n";
        }
        return result;
    }

    std::string loop_arguments(const detail::MslLoopOutline &outline, bool declarations) const {
        std::string result;
        const auto add = [&](std::string value) {
            if (!result.empty()) result += ", ";
            result += std::move(value);
        };
        for (const auto index : outline.parameters)
            add(declarations ? resource_declaration(index) : "arg" + std::to_string(index));
        if (outline.metadata) add(declarations ? "constant RunesParams &runes_params" : "runes_params");
        for (const auto index : outline.private_arrays) {
            const auto &a = _function.private_allocations[index];
            std::string value = "private" + std::to_string(index);
            if (declarations)
                value = "thread " + msl_type(a.element_type) + " (&" + value + ")[" + std::to_string(a.count) + "]";
            add(std::move(value));
        }
        for (const auto id : outline.locals) {
            std::string value = "v" + std::to_string(id);
            if (declarations) value = "thread " + msl_type(_function.node(id).type) + " &" + value;
            add(std::move(value));
        }
        for (const auto kind : outline.builtins)
            add((declarations ? std::string{"uint3 "} : std::string{}) + detail::msl_outline_builtin(kind));
        return result;
    }

    std::string loop_helpers() {
        std::string result;
        for (const auto &outline : _outlines) {
            Generator helper{_function, _layout, _options, _textures};
            helper._only_statement = outline.statement;
            helper.emit_block(_function.entry_block, 1u);
            if (helper._error) {
                _error = std::move(helper._error);
                return {};
            }
            result += "__attribute__((noinline)) void runes_loop_" + std::to_string(outline.index) + "(" +
                      loop_arguments(outline, true) + ") {\n";
            result += helper._locals.declarations(1u) + helper._expressions.declarations(1u);
            result.append(helper._out.view());
            result += "}\n\n";
        }
        return result;
    }

    void indent(std::size_t depth) {
        for (std::size_t i = 0; i < depth; ++i) {
            _out << "    ";
        }
    }

    void source_comment(const SourceLocation &location, std::size_t depth) {
        if (location.file.empty()) {
            return;
        }
        indent(depth);
        _out << "// " << location.file << ':' << location.line << '\n';
    }

    [[nodiscard]] std::string expression(ir::NodeId id) { return _expressions.expression(id); }

    void emit_atomic(const ir::Node &node, std::size_t depth) {
        _locals.add(node.id);
        const bool float_atomic = node.type.scalar == runes::ScalarKind::f32;
        _uses_float_atomic_add |= float_atomic;
        const auto atomic_type = float_atomic                                 ? "atomic_float"
                                 : node.type.scalar == runes::ScalarKind::i32 ? "atomic_int"
                                                                              : "atomic_uint";
        indent(depth);
        _out << "v" << node.id << " = atomic_fetch_add_explicit((device " << atomic_type << " *)(arg" << node.index
             << " + " << expression(node.operands[0]) << "), " << expression(node.operands[1])
             << ", memory_order_relaxed);\n";
    }

    void emit_trace(const ir::Node &node, std::size_t depth) {
        const auto closest = node.kind == ir::NodeKind::trace_closest;
        if (closest) {
            _uses_closest = true;
            _closest_traces.push_back(node.id);
        } else {
            _uses_occluded = true;
            _locals.add(node.id);
        }
        indent(depth);
        _out << (closest ? "runes_trace" : "v") << node.id << " = "
             << (closest ? "runes_trace_closest" : "runes_trace_occluded") << "(arg" << node.index << ", "
             << "runes_params.buffer_sizes[" << node.index << "], " << expression(node.operands[0]) << ", "
             << expression(node.operands[1]) << ", " << expression(node.operands[2]) << ");\n";
    }

    [[nodiscard]] std::string trace_declarations() const {
        std::ostringstream out;
        for (const auto id : _closest_traces) {
            out << "    RunesTraceResult runes_trace" << id << ";\n";
        }
        return std::move(out).str();
    }

    void emit_tile_dot(const ir::Statement &statement, std::size_t depth) {
        const auto &layout = _matrices.layouts.at(statement.index);
        if (!layout) {
            emit_block(statement.body, depth);
            return;
        }
        const auto &dot = _function.tile_dots[statement.index];
        const auto line = [&](const std::string &text) {
            indent(depth + 1);
            _out << text << '\n';
        };
        indent(depth);
        _out << "{ // native FP16 tile dot, FP32 accumulator\n";
        const auto number = [](auto value) { return std::to_string(value) + "u"; };
        const auto pn = number(layout->n), pk = number(layout->k);
        const auto m = number(dot.m), n = number(dot.n), k = number(dot.k), group = number(dot.group_size);
        const auto a = "shared" + std::to_string(dot.shared_a);
        const auto b = "shared" + std::to_string(dot.shared_b);
        line("for (uint i = runes_thread_id.x; i < " + number(layout->m * layout->k) + "; i += " + group + ") {");
        line("    uint row = i / " + pk + ", col = i % " + pk + ";");
        line("    runes_tile_a[i] = (row < " + m + " && col < " + k + ") ? half(" + a + "[row * " + k +
             " + col]) : half(0);");
        line("}");
        line("for (uint i = runes_thread_id.x; i < " + number(layout->k * layout->n) + "; i += " + group + ") {");
        line("    uint row = i / " + pn + ", col = i % " + pn + ";");
        line("    runes_tile_b[i] = (row < " + k + " && col < " + n + ") ? half(" + b + "[row * " + n +
             " + col]) : half(0);");
        line("}");
        line("threadgroup_barrier(mem_flags::mem_threadgroup);");
        line("for (uint tile = runes_simdgroup_id; tile < " + number((layout->m / 8) * (layout->n / 8)) +
             "; tile += " + number(dot.group_size / 32) + ") {");
        line("    uint row = (tile / " + number(layout->n / 8) + ") * 8u, col = (tile % " + number(layout->n / 8) +
             ") * 8u;");
        line("    auto acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);");
        line("    for (uint k = 0; k < " + pk + "; k += 8u) {");
        line("        simdgroup_half8x8 av, bv;");
        line("        simdgroup_load(av, runes_tile_a + row * " + pk + " + k, " + pk + ");");
        line("        simdgroup_load(bv, runes_tile_b + k * " + pn + " + col, " + pn + ");");
        line("        simdgroup_multiply_accumulate(acc, av, bv, acc);");
        line("    }");
        line("    simdgroup_store(acc, runes_tile_output + row * " + pn + " + col, " + pn + ");");
        line("}");
        line("threadgroup_barrier(mem_flags::mem_threadgroup);");
        line("for (uint i = runes_thread_id.x; i < " + number(dot.m * dot.n) + "; i += " + group + ") {");
        line("    private" + std::to_string(dot.private_output) + "[i / " + group + "] = runes_tile_output[(i / " + n +
             ") * " + pn + " + i % " + n + "];");
        line("}");
        // Scratch is shared by successive dots, including dots inside loops.
        line("threadgroup_barrier(mem_flags::mem_threadgroup);");
        indent(depth);
        _out << "}\n";
    }

    void emit_block(ir::BlockId id, std::size_t depth) {
        const auto &statements = _function.block(id).statements;
        for (const auto &statement : statements) {
            if (_only_statement && id == _function.entry_block && &statement != _only_statement) continue;
            source_comment(statement.location, depth);
            if (!_only_statement && id == _function.entry_block) {
                const auto found = std::find_if(_outlines.begin(), _outlines.end(),
                                                [&](const auto &outline) { return outline.statement == &statement; });
                if (found != _outlines.end()) {
                    indent(depth);
                    _out << "runes_loop_" << found->index << '(' << loop_arguments(*found, false) << ");\n";
                    continue;
                }
            }
            switch (statement.kind) {
            case ir::StatementKind::call: {
                const auto &site = _function.module.calls[statement.index];
                indent(depth);
                _out << "runes_callable_" << site.function << '('
                     << callable_arguments(_function.module.functions[site.function], &site) << ");\n";
                break;
            }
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
                if (type.is_bool()) value = msl_type({runes::ScalarKind::u32, type.lanes}) + '(' + value + ')';
                _out << detail::msl_storage_reference(_function, statement.index, expression(statement.operands[0]),
                                                      type, statement.byte_offset)
                     << " = " << value << ";\n";
                break;
            }
            case ir::StatementKind::texture_write:
                indent(depth);
                _out << "arg" << statement.index << ".write(" << expression(statement.operands[1]) << ", "
                     << expression(statement.operands[0]) << ");\n";
                // Make this thread's writes visible to its later reads,
                // including reads through another binding of this texture.
                if (_function.parameters[statement.index].access == runes::ResourceAccess::read_write) {
                    indent(depth);
                    _out << "arg" << statement.index << ".fence();\n";
                }
                break;
            case ir::StatementKind::private_write:
                indent(depth);
                _out << "private" << statement.index << '[' << expression(statement.operands[0])
                     << "] = " << expression(statement.operands[1]) << ";\n";
                break;
            case ir::StatementKind::shared_write: {
                auto type = _function.shared_allocations[statement.index].element_type;
                const bool boolean = type.is_bool();
                if (boolean) type.scalar = runes::ScalarKind::u32;
                indent(depth);
                _out << "shared" << statement.index << '[' << expression(statement.operands[0]) << "] = ";
                if (boolean) _out << msl_type(type) << '(';
                _out << expression(statement.operands[1]);
                if (boolean) _out << ')';
                _out << ";\n";
                break;
            }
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
            case ir::StatementKind::tile_dot:
                emit_tile_dot(statement, depth);
                break;
            case ir::StatementKind::expression: {
                const auto &node = _function.node(statement.operands[0]);
                if (node.kind == ir::NodeKind::trace_closest || node.kind == ir::NodeKind::trace_occluded) {
                    emit_trace(node, depth);
                } else if (node.kind == ir::NodeKind::subgroup_sum) {
                    _locals.add(node.id);
                    indent(depth);
                    _out << "v" << node.id << " = simd_sum(" << expression(node.operands[0]) << ");\n";
                } else if (node.kind == ir::NodeKind::atomic_fetch_add) {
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
    [[nodiscard]] bool uses_float_atomic_add() const noexcept { return _uses_float_atomic_add; }
    [[nodiscard]] bool uses_tile_matmul() const noexcept { return _matrices.used(); }

    Generator(const ir::Function &function, const BindingLayout &layout, MslOptions options,
              std::span<const detail::TextureUsage> textures)
        : _function{function}, _layout{layout}, _textures{textures},
          _expressions{function, _error, {}, options.fast_math},
          _matrices{detail::tile_matrix_storage(function, 8, 8, 8, 32,
                                                options.native_tile_matmul ? options.threadgroup_size : 0,
                                                options.max_shared_bytes)},
          _options{options} {}

    [[nodiscard]] std::expected<std::string, Error> run() {
        _outlines = detail::msl_loop_outlines(_function);
        const auto count = std::max<std::size_t>(1u, _function.parameters.size());
        _out << "struct RunesParams {\n"
                "    uint3 dispatch_size;\n"
                "    uint buffer_sizes["
             << count << "];\n";
        for (std::size_t i = 0; i < _function.parameters.size(); ++i) {
            const auto &p = _function.parameters[i];
            if (p.kind == ParameterKind::value)
                _out << "    uint value" << i << '[' << p.element_type.storage_scalar_count() << "];\n";
        }
        _out << "};\n\n";
        const auto indirect = _layout.uses_argument_buffer;
        if (indirect) {
            _out << "struct RunesArguments {\n";
        } else {
            _out << "kernel void " << _function.name << "(\n";
        }
        const auto attribute = [&](std::size_t i, std::string_view table) {
            _out << " [[" << (indirect ? "id" : table) << '(' << _layout.parameters[i].slot << ")]]"
                 << (indirect ? ";\n" : ",\n");
        };
        for (std::size_t i = 0; i < _function.parameters.size(); ++i) {
            const auto kind = _function.parameters[i].kind;
            if (kind == ParameterKind::value) continue;
            _out << "    " << resource_declaration(i, indirect);
            attribute(i, kind == ParameterKind::texture ? "texture"
                         : kind == ParameterKind::sampler ? "sampler" : "buffer");
        }
        if (indirect) {
            _out << "};\n\nkernel void " << _function.name
                 << "(\n"
                    "    constant RunesArguments &runes_args [[buffer(0)]],\n";
        }
        _out << "    constant RunesParams &runes_params [[buffer(" << _layout.metadata_buffer_slot
             << ")]],\n"
                "    uint3 runes_dispatch_id [[thread_position_in_grid]],\n"
                "    uint3 runes_thread_id [[thread_position_in_threadgroup]],\n"
                "    uint3 runes_threadgroup_id [[threadgroup_position_in_grid]],\n"
                "    uint3 runes_threadgroup_size [[threads_per_threadgroup]]";
        if (_matrices.used()) _out << ",\n    uint runes_simdgroup_id [[simdgroup_index_in_threadgroup]]";
        for (const auto kind : {ir::NodeKind::subgroup_size, ir::NodeKind::subgroup_lane_id}) {
            if (std::any_of(_function.nodes.begin(), _function.nodes.end(),
                            [&](const auto &node) { return node.kind == kind; }))
                _out << (kind == ir::NodeKind::subgroup_size
                             ? ",\n    uint runes_subgroup_size [[threads_per_simdgroup]]"
                             : ",\n    uint runes_subgroup_lane_id [[thread_index_in_simdgroup]]");
        }
        _out << ") {\n";
        if (indirect) {
            for (std::size_t i = 0; i < _function.parameters.size(); ++i) {
                const auto &parameter = _function.parameters[i];
                if (parameter.kind == ParameterKind::value) continue;
                if (parameter.texture_count) {
                    _out << "    constant auto &arg" << i << " = runes_args.arg" << i << ";\n";
                } else if (parameter.kind == runes::ParameterKind::uniform && !parameter.element_type.is_aggregate()) {
                    _out << "    constant " << msl_type(parameter.element_type) << " &arg" << i << " = *runes_args.arg"
                         << i << ";\n";
                } else {
                    _out << "    auto arg" << i << " = runes_args.arg" << i << ";\n";
                }
            }
        }
        _out << detail::msl_private_declarations(_function, 1u);
        for (std::size_t i = 0; i < _function.shared_allocations.size(); ++i) {
            const auto &allocation = _function.shared_allocations[i];
            indent(1);
            // Use word storage for booleans; native threadgroup bool storage
            // loses mask writes on the tested Apple Metal compiler.
            auto storage = allocation.element_type;
            if (storage.is_bool()) storage.scalar = runes::ScalarKind::u32;
            _out << "threadgroup " << msl_type(storage) << " shared" << i << '[' << allocation.count << "];\n";
        }
        if (_matrices.used()) {
            _out << "    threadgroup half runes_tile_a[" << _matrices.a
                 << "];\n"
                    "    threadgroup half runes_tile_b["
                 << _matrices.b
                 << "];\n"
                    "    threadgroup float runes_tile_output["
                 << _matrices.output << "];\n";
        }
        auto prefix = std::move(_out).str();
        _out.str({});
        _out.clear();
        emit_block(_function.entry_block, 1u);
        _out << "}\n";
        if (_error) {
            return std::unexpected(*_error);
        }
        auto helpers = callable_helpers();
        if (_error) return std::unexpected(*_error);
        helpers += loop_helpers();
        if (_error) return std::unexpected(*_error);
        std::string prelude = "#include <metal_stdlib>\nusing namespace metal;\n";
        if (_matrices.used()) prelude += "#include <metal_simdgroup_matrix>\n";
        const auto uses_acceleration_structure =
            std::any_of(_function.parameters.begin(), _function.parameters.end(), [](const auto &parameter) {
                return parameter.kind == runes::ParameterKind::acceleration_structure;
            });
        if (uses_acceleration_structure) {
            prelude += "#include <metal_raytracing>\nusing namespace metal::raytracing;\n";
            prelude += detail::msl_accel_argument_type;
        }
        prelude += '\n';
        if (_uses_closest || _uses_occluded) {
            prelude += detail::msl_curve_intersection_helper();
            prelude += detail::msl_curve_candidate_helper;
        }
        if (_uses_closest) {
            prelude += detail::msl_ray_result_type;
            prelude += detail::msl_trace_closest_helper;
        }
        if (_uses_occluded) {
            prelude += detail::msl_trace_occluded_helper;
        }
        if (!helpers.empty()) {
            const auto entry = prefix.find("kernel void ");
            prefix.insert(entry, helpers);
        }
        prelude += prefix;
        prelude += _locals.declarations(1u);
        prelude += trace_declarations();
        prelude += _expressions.declarations(1u);
        prelude += detail::msl_private_initialization(_function, 1u);
        prelude.append(_out.view());
        return prelude;
    }
};

} // namespace

std::expected<BindingLayout, Error> msl_binding_layout(const ir::Function &function) {
    return msl_binding_layout(function, false);
}

std::expected<BindingLayout, Error> msl_binding_layout(const ir::Function &function, bool force_argument_buffer) {
    if (force_argument_buffer && function.entry != runes::EntryKind::compute) {
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "MSL argument-buffer specialization requires a compute entry"});
    }
    BindingLayout layout;
    auto value_words = detail::dispatch_value_words(function);
    if (!value_words) return std::unexpected(value_words.error());
    layout.value_words = *value_words;
    std::uint32_t value_offset{};
    std::uint32_t buffer = function.entry == runes::EntryKind::vertex ? 1u : 0u;
    std::uint32_t texture = 0;
    std::uint32_t sampler = 0;
    std::uint64_t table_ids = 0;
    for (const auto &parameter : function.parameters) {
        if (parameter.texture_count) {
            layout.parameters.push_back({parameter.kind, static_cast<std::uint32_t>(table_ids)});
            table_ids += parameter.texture_count;
            if (table_ids > UINT32_MAX)
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                                             .message = "Metal texture table descriptor IDs overflow"});
            continue;
        }
        if (parameter.kind == ParameterKind::value) {
            layout.parameters.push_back({parameter.kind, value_offset});
            value_offset += static_cast<std::uint32_t>(parameter.element_type.storage_scalar_count());
            continue;
        }
        if (parameter.kind == runes::ParameterKind::acceleration_structure &&
            function.entry != runes::EntryKind::compute) {
            return std::unexpected(
                Error{.code = ErrorCode::unsupported,
                      .message = "acceleration structures require a compute entry in the MSL backend"});
        }
        auto &slot = parameter.kind == runes::ParameterKind::texture   ? texture
                     : parameter.kind == runes::ParameterKind::sampler ? sampler
                                                                       : buffer;
        layout.parameters.push_back({parameter.kind, slot++});
    }
    layout.metadata_buffer_slot = function.entry == runes::EntryKind::compute ? buffer : 30;
    if (table_ids && function.entry != runes::EntryKind::compute) {
        layout.uses_argument_buffer = true;
        layout.argument_buffer_slot = buffer++;
    }
    if ((table_ids && function.entry == runes::EntryKind::compute) ||
        (force_argument_buffer && (buffer || texture || sampler)) ||
        buffer > (function.entry == runes::EntryKind::compute ? 29u : 30u) || texture > 31u ||
        sampler > 16u || (function.entry != runes::EntryKind::compute && function.parameters.size() > 32u)) {
        if (function.entry == runes::EntryKind::compute) {
            layout.uses_argument_buffer = true;
            layout.metadata_buffer_slot = 1;
            std::uint64_t id{};
            for (std::size_t i = 0; i < layout.parameters.size(); ++i) {
                auto &p = layout.parameters[i];
                if (p.kind == ParameterKind::value) continue;
                p.slot = static_cast<std::uint32_t>(id);
                id += std::max(1u, function.parameters[i].texture_count);
                if (id > UINT32_MAX)
                    return std::unexpected(Error{.code = ErrorCode::unsupported,
                                                 .message = "Metal argument descriptor IDs overflow"});
            }
            return layout;
        }
        return std::unexpected(
            Error{.code = ErrorCode::unsupported, .message = "shader resource count exceeds Metal binding limits"});
    }
    return layout;
}

std::expected<MslArtifact, Error> compile_msl(const ir::Function &function) { return compile_msl(function, {}); }

std::expected<MslArtifact, Error> compile_msl(const ir::Function &function, MslOptions options) {
    if (function.entry != runes::EntryKind::compute) {
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "this MSL entry generator currently accepts compute kernels"});
    }
    if (auto result = ir::validate(function); !result) {
        return std::unexpected(result.error());
    }
    if (ir::has_aggregate_values(function))
        return compile_msl(*ir::lower_aggregates(std::make_shared<const ir::Function>(function)), options);
    const auto textures = detail::texture_usage(function);
    for (std::size_t parameter = 0; parameter < function.parameters.size(); ++parameter) {
        if (function.parameters[parameter].kind != runes::ParameterKind::texture) {
            continue;
        }
        if (textures[parameter].conflicts(function.parameters[parameter].access)) {
            return std::unexpected(Error{
                .code = ErrorCode::unsupported,
                .message = "a v0.1 texture parameter cannot mix sampling with read/write access",
            });
        }
    }
    auto layout = msl_binding_layout(function, options.force_argument_buffer);
    if (!layout) {
        return std::unexpected(layout.error());
    }
    auto generator = Generator{function, *layout, options, textures};
    auto source = generator.run();
    if (!source) {
        return std::unexpected(source.error());
    }
    return MslArtifact{std::move(*source), std::move(*layout), generator.uses_float_atomic_add(),
                       generator.uses_tile_matmul()};
}

std::expected<std::string, Error> generate_msl(const ir::Function &function) {
    auto artifact = compile_msl(function);
    if (!artifact) {
        return std::unexpected(artifact.error());
    }
    return std::move(artifact->source);
}

} // namespace runes::codegen
