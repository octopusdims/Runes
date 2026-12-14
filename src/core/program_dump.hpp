#pragma once
#include <runes/core/program.hpp>
#include <sstream>

namespace runes::detail {

template <typename NodeKind> [[nodiscard]] std::string_view node_kind_name(NodeKind kind) {
    switch (kind) {
    case NodeKind::constant:
        return "const";
    case NodeKind::local:
        return "local";
    case NodeKind::unary:
        return "unary";
    case NodeKind::binary:
        return "binary";
    case NodeKind::cast:
        return "cast";
    case NodeKind::construct:
        return "construct";
    case NodeKind::extract:
        return "extract";
    case NodeKind::aggregate_extract:
        return "field";
    case NodeKind::aggregate_insert:
        return "insert_field";
    case NodeKind::dispatch_id:
        return "dispatch_id";
    case NodeKind::dispatch_size:
        return "dispatch_size";
    case NodeKind::thread_id:
        return "thread_id";
    case NodeKind::threadgroup_id:
        return "threadgroup_id";
    case NodeKind::threadgroup_size:
        return "threadgroup_size";
    case NodeKind::stage_input:
        return "stage_input";
    case NodeKind::vertex_id:
        return "vertex_id";
    case NodeKind::instance_id:
        return "instance_id";
    case NodeKind::buffer_size:
        return "buffer_size";
    case NodeKind::buffer_read:
        return "buffer_read";
    case NodeKind::uniform_read:
        return "uniform_read";
    case NodeKind::texture_size:
        return "texture_size";
    case NodeKind::texture_read:
        return "texture_read";
    case NodeKind::texture_sample_level:
        return "texture_sample_level";
    case NodeKind::private_read:
        return "private_read";
    case NodeKind::shared_read:
        return "shared_read";
    case NodeKind::atomic_fetch_add:
        return "atomic_fetch_add";
    case NodeKind::intrinsic:
        return "intrinsic";
    case NodeKind::bitcast:
        return "bitcast";
    case NodeKind::trace_closest:
        return "trace_closest";
    case NodeKind::trace_occluded:
        return "trace_occluded";
    case NodeKind::trace_result:
        return "trace_result";
    case NodeKind::subgroup_size:
        return "subgroup_size";
    case NodeKind::subgroup_lane_id:
        return "subgroup_lane_id";
    case NodeKind::subgroup_sum:
        return "subgroup_sum";
    }
    return "unknown";
}

template <typename StatementKind> [[nodiscard]] std::string_view statement_kind_name(StatementKind kind) {
    if (kind == StatementKind::call) return "call";
    if constexpr (requires { StatementKind::return_values; }) {
        if (kind == StatementKind::return_values) return "return_values";
        if (kind == StatementKind::tile) return "tile";
    }
    switch (kind) {
    case StatementKind::declare_local:
        return "declare";
    case StatementKind::assign_local:
        return "assign";
    case StatementKind::buffer_write:
        return "buffer_write";
    case StatementKind::texture_write:
        return "texture_write";
    case StatementKind::private_write:
        return "private_write";
    case StatementKind::shared_write:
        return "shared_write";
    case StatementKind::set_position:
        return "set_position";
    case StatementKind::set_varying:
        return "set_varying";
    case StatementKind::set_color:
        return "set_color";
    case StatementKind::if_:
        return "if";
    case StatementKind::for_:
        return "for";
    case StatementKind::while_:
        return "while";
    case StatementKind::loop:
        return "loop";
    case StatementKind::break_:
        return "break";
    case StatementKind::continue_:
        return "continue";
    case StatementKind::return_:
        return "return";
    case StatementKind::barrier:
        return "barrier";
    case StatementKind::expression:
        return "expression";
    case StatementKind::tile_dot:
        return "tile_dot";
    }
    return "unknown";
}

template <typename Function> std::string dump_program(const Function &f) {
    using NodeKind = decltype(f.nodes.front().kind);
    using StatementKind = decltype(f.blocks.front().statements.front().kind);
    constexpr std::uint32_t invalid_node = ~0u, invalid_block = ~0u;
    std::ostringstream out;
    const auto entry = f.entry == EntryKind::compute ? "compute" : f.entry == EntryKind::vertex ? "vertex" : "fragment";
    out << "func @" << f.name << " [" << entry;
    if (f.entry == EntryKind::compute) {
        out << static_cast<unsigned>(f.dimensions) << 'd';
    }
    out << "](";
    for (std::size_t i = 0; i < f.parameters.size(); ++i) {
        if (i != 0u) {
            out << ", ";
        }
        const auto kind = f.parameters[i].kind == ParameterKind::buffer                   ? "buffer"
                          : f.parameters[i].kind == ParameterKind::texture                ? "texture"
                          : f.parameters[i].kind == ParameterKind::sampler                ? "sampler"
                          : f.parameters[i].kind == ParameterKind::acceleration_structure ? "accel"
                          : f.parameters[i].kind == ParameterKind::value                  ? "value"
                                                                                          : "uniform";
        const auto access = f.parameters[i].access == ResourceAccess::read    ? "read"
                            : f.parameters[i].access == ResourceAccess::write ? "write"
                                                                              : "read_write";
        out << '%' << i << ": " << kind << '<' << f.parameters[i].element_type.to_string() << "," << access << '>';
        if (f.parameters[i].texture_count) out << '[' << f.parameters[i].texture_count << ']';
    }
    out << ") {\n";
    for (std::size_t i = 0; i < f.tile_dots.size(); ++i) {
        const auto &dot = f.tile_dots[i];
        out << "  tile_dot @" << i << " [" << dot.m << ',' << dot.n << ',' << dot.k << "] group=" << dot.group_size
            << " fp16=" << dot.fp16_inputs << '\n';
    }
    for (std::size_t i = 0; i < f.private_allocations.size(); ++i) {
        out << "  private @" << i << " : " << f.private_allocations[i].element_type.to_string() << '['
            << f.private_allocations[i].count << "]\n";
    }
    for (std::size_t i = 0; i < f.shared_allocations.size(); ++i) {
        out << "  shared @" << i << " : " << f.shared_allocations[i].element_type.to_string() << '['
            << f.shared_allocations[i].count << "]\n";
    }
    for (const auto &node : f.nodes) {
        out << "  %" << node.id << " : " << node.type.to_string() << " = " << node_kind_name(node.kind);
        for (auto operand : node.operands) {
            if (operand != invalid_node) {
                out << " %" << operand;
            }
        }
        if (node.kind == NodeKind::constant) {
            out << " [bits=";
            for (std::size_t i = 0; i < node.type.storage_scalar_count() && i < 4u; ++i) {
                if (i != 0u) {
                    out << ',';
                }
                out << node.immediate[i];
            }
            out << ']';
        }
        if (node.kind == NodeKind::unary) {
            out << " [op=" << static_cast<unsigned>(node.unary) << ']';
        }
        if (node.kind == NodeKind::binary) {
            out << " [op=" << static_cast<unsigned>(node.binary) << ']';
        }
        if (node.immutable) out << " [immutable]";
        if (node.kind == NodeKind::intrinsic) {
            constexpr std::array names{"sqrt", "sin",  "cos",  "floor", "atan2",       "acos",        "exp", "isfinite",
                                       "pow",  "exp2", "log2", "fma",   "ordered_min", "ordered_max", "abs"};
            const auto op = static_cast<std::size_t>(node.intrinsic);
            out << " [op=" << (op < names.size() ? names[op] : "unknown") << ']';
        }
        if (node.kind == NodeKind::construct) {
            out << " [count=" << node.immediate[0] << ']';
        }
        if (node.kind == NodeKind::aggregate_extract || node.kind == NodeKind::aggregate_insert) {
            out << " [field=" << node.index;
            if (node.operands[0] < f.nodes.size()) {
                const auto type = f.node(node.operands[0]).type;
                if (type.is_aggregate() && node.index < type.aggregate->fields.size())
                    out << ':' << type.aggregate->fields[node.index].name;
            }
            out << ']';
        }
        if (node.kind == NodeKind::trace_result) {
            constexpr std::array names{"distance", "instance_id", "primitive_id", "barycentric"};
            out << " [field=" << (node.index < names.size() ? names[node.index] : "unknown") << ']';
        }
        if (node.kind == NodeKind::extract || node.kind == NodeKind::dispatch_id ||
            node.kind == NodeKind::dispatch_size || node.kind == NodeKind::thread_id ||
            node.kind == NodeKind::threadgroup_id || node.kind == NodeKind::threadgroup_size ||
            node.kind == NodeKind::stage_input) {
            out << " [index=" << node.index << ']';
        }
        if (node.kind == NodeKind::buffer_read || node.kind == NodeKind::buffer_size ||
            node.kind == NodeKind::uniform_read || node.kind == NodeKind::texture_read ||
            node.kind == NodeKind::texture_size || node.kind == NodeKind::texture_sample_level ||
            node.kind == NodeKind::atomic_fetch_add || node.kind == NodeKind::trace_closest ||
            node.kind == NodeKind::trace_occluded) {
            out << " [arg=" << node.index << ']';
        }
        if (node.kind == NodeKind::private_read) {
            out << " [private=" << node.index << ']';
        }
        if ((node.kind == NodeKind::buffer_read || node.kind == NodeKind::uniform_read ||
             node.kind == NodeKind::private_read) &&
            (node.immediate[0] || node.immediate[2])) {
            out << " [byte_offset=" << node.immediate[0] << ", component=" << node.immediate[1] << ']';
        }
        if (node.kind == NodeKind::shared_read) {
            out << " [shared=" << node.index << ']';
        }
        if (node.kind == NodeKind::texture_sample_level) {
            out << " [sampler=" << node.immediate[0] << ']';
        }
        out << '\n';
    }
    for (const auto &block : f.blocks) {
        out << "  ^bb" << block.id << ":\n";
        for (const auto &stmt : block.statements) {
            out << "    " << statement_kind_name(stmt.kind);
            for (auto operand : stmt.operands) {
                if (operand != invalid_node) {
                    out << " %" << operand;
                }
            }
            if (stmt.body != invalid_block) {
                out << " ^bb" << stmt.body;
            }
            if (stmt.else_body != invalid_block) {
                out << " else ^bb" << stmt.else_body;
            }
            if (stmt.kind == StatementKind::buffer_write) {
                out << " [arg=" << stmt.index << ']';
            }
            if (stmt.kind == StatementKind::texture_write) {
                out << " [arg=" << stmt.index << ']';
            }
            if (stmt.kind == StatementKind::private_write) {
                out << " [private=" << stmt.index << ']';
            }
            if ((stmt.kind == StatementKind::buffer_write || stmt.kind == StatementKind::private_write) &&
                stmt.byte_offset != 0) {
                out << " [byte_offset=" << stmt.byte_offset << ']';
            }
            if (stmt.kind == StatementKind::shared_write) {
                out << " [shared=" << stmt.index << ']';
            }
            if (stmt.kind == StatementKind::tile_dot) {
                out << " [dot=" << stmt.index << ']';
            }
            if (stmt.kind == StatementKind::set_varying || stmt.kind == StatementKind::set_color) {
                out << " [location=" << stmt.index << ']';
            }
            if constexpr (requires { f.module; }) {
                if (stmt.kind == StatementKind::call && stmt.index < f.module.calls.size()) {
                    const auto &call = f.module.calls[stmt.index];
                    out << " @fn" << call.function;
                    for (auto arg : call.arguments) out << " %" << arg;
                }
            }
            if constexpr (requires { f.calls; }) {
                if (stmt.kind == StatementKind::tile) out << " [operation=" << stmt.index << ']';
                if (stmt.kind == StatementKind::call && stmt.index < f.calls.size()) {
                    const auto &call = f.calls[stmt.index];
                    out << " @" << (call.callee ? call.callee->name : "<empty>");
                    for (const auto &arg : call.arguments)
                        out << " %" << (arg.mode == decltype(arg.mode)::resource ? arg.resource_parameter : arg.node);
                    out << " ->";
                    for (auto result : call.results) out << " %" << result;
                }
                if (stmt.kind == StatementKind::return_values && stmt.index < f.returns.size())
                    for (auto value : f.returns[stmt.index].values) out << " %" << value;
                if (stmt.dispatch_selector != invalid_node)
                    out << " [candidate %" << stmt.dispatch_selector << '=' << stmt.dispatch_tag << ']';
            }
            out << '\n';
        }
    }
    if constexpr (requires { f.module; }) {
        for (std::size_t i = 0; i < f.module.functions.size(); ++i) {
            const auto &fn = f.module.functions[i];
            out << "  func @fn" << i << " block=" << fn.entry_block;
            for (auto p : fn.parameters) out << " %" << p;
            out << '\n';
        }
    }
    out << "}\n";
    return out.str();
}

} // namespace runes::detail
