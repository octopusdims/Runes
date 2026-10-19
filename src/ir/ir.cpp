#include <runes/ir.hpp>

#include <bit>
#include <functional>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace runes {

std::string Error::describe() const {
    std::ostringstream out;
    if (!location.file.empty()) {
        out << location.file << ':' << location.line << ':' << location.column << ": ";
    }
    out << message;
    if (node_id != std::numeric_limits<std::uint32_t>::max()) {
        out << " [node %" << node_id << ']';
    }
    return out.str();
}

} // namespace runes

namespace runes::ir {

std::string Type::to_string() const {
    std::string base;
    switch (scalar) {
    case ScalarKind::void_:
        base = "void";
        break;
    case ScalarKind::bool_:
        base = "bool";
        break;
    case ScalarKind::i32:
        base = "i32";
        break;
    case ScalarKind::u32:
        base = "u32";
        break;
    case ScalarKind::f32:
        base = "f32";
        break;
    }
    if (lanes > 1u) {
        base += 'x' + std::to_string(lanes);
    }
    if (columns > 1u) {
        base += 'x' + std::to_string(columns);
    }
    return base;
}

std::size_t Type::size_bytes() const {
    if (is_void()) {
        return 0u;
    }
    // Runes' canonical word-based storage ABI pads three-lane vectors to four.
    // Backends adapt their native types to this ABI; it is not a claim about every GPU ABI.
    const auto storage_lanes = lanes == 3u ? 4u : lanes;
    return static_cast<std::size_t>(storage_lanes) * columns * sizeof(std::uint32_t);
}

const Node &Function::node(NodeId id) const {
    if (id >= nodes.size()) {
        throw std::out_of_range{"invalid Runes node id"};
    }
    return nodes[id];
}

Node &Function::node(NodeId id) {
    if (id >= nodes.size()) {
        throw std::out_of_range{"invalid Runes node id"};
    }
    return nodes[id];
}

const Block &Function::block(BlockId id) const {
    if (id >= blocks.size()) {
        throw std::out_of_range{"invalid Runes block id"};
    }
    return blocks[id];
}

Block &Function::block(BlockId id) {
    if (id >= blocks.size()) {
        throw std::out_of_range{"invalid Runes block id"};
    }
    return blocks[id];
}

namespace {

[[nodiscard]] std::string_view node_kind_name(NodeKind kind) {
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

[[nodiscard]] std::string_view statement_kind_name(StatementKind kind) {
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

} // namespace

std::string dump(const Function &f) {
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
                                                                                          : "uniform";
        const auto access = f.parameters[i].access == Access::read    ? "read"
                            : f.parameters[i].access == Access::write ? "write"
                                                                      : "read_write";
        out << '%' << i << ": " << kind << '<' << f.parameters[i].element_type.to_string() << "," << access << '>';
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
        if (node.kind == NodeKind::intrinsic) {
            constexpr std::array names{"sqrt", "sin",      "cos", "floor", "atan2", "acos",
                                       "exp",  "isfinite", "pow", "exp2",  "log2",  "fma", "ordered_min", "ordered_max", "abs"};
            const auto op = static_cast<std::size_t>(node.intrinsic);
            out << " [op=" << (op < names.size() ? names[op] : "unknown") << ']';
        }
        if (node.kind == NodeKind::construct) {
            out << " [count=" << node.immediate[0] << ']';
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
            if (stmt.kind == StatementKind::shared_write) {
                out << " [shared=" << stmt.index << ']';
            }
            if (stmt.kind == StatementKind::tile_dot) {
                out << " [dot=" << stmt.index << ']';
            }
            if (stmt.kind == StatementKind::set_varying || stmt.kind == StatementKind::set_color) {
                out << " [location=" << stmt.index << ']';
            }
            out << '\n';
        }
    }
    out << "}\n";
    return out.str();
}

std::uint64_t stable_hash(const Function &f) {
    // Hash explicit fields, never object padding, source locations or formatted text.
    // Fixed-width little-endian encoding keeps the result independent of host ABI
    // and locale; lengths delimit variable-sized sequences.
    std::uint64_t hash = 14695981039346656037ull;
    const auto byte = [&](std::uint8_t value) {
        hash ^= value;
        hash *= 1099511628211ull;
    };
    const auto integer = [&]<std::unsigned_integral T>(T value) {
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            byte(static_cast<std::uint8_t>(value));
            value >>= 8u;
        }
    };
    const auto type = [&](Type value) {
        byte(static_cast<std::uint8_t>(value.scalar));
        byte(value.lanes);
        byte(value.columns);
    };
    integer(static_cast<std::uint64_t>(f.name.size()));
    for (const auto c : f.name) {
        byte(static_cast<std::uint8_t>(c));
    }
    byte(static_cast<std::uint8_t>(f.entry));
    byte(f.dimensions);
    integer(f.entry_block);

    integer(static_cast<std::uint64_t>(f.parameters.size()));
    for (const auto &parameter : f.parameters) {
        byte(static_cast<std::uint8_t>(parameter.kind));
        type(parameter.element_type);
        byte(static_cast<std::uint8_t>(parameter.access));
    }
    const auto allocations = [&](const auto &values) {
        integer(static_cast<std::uint64_t>(values.size()));
        for (const auto &allocation : values) {
            type(allocation.element_type);
            integer(allocation.count);
        }
    };
    allocations(f.private_allocations);
    allocations(f.shared_allocations);
    if (!f.tile_dots.empty()) {
        integer(std::uint64_t{0x54494c45444f54});
        integer(static_cast<std::uint64_t>(f.tile_dots.size()));
        for (const auto &dot : f.tile_dots) {
            integer(dot.shared_a);
            integer(dot.shared_b);
            integer(dot.private_output);
            integer(dot.m);
            integer(dot.n);
            integer(dot.k);
            integer(dot.group_size);
            byte(dot.fp16_inputs);
        }
    }

    integer(static_cast<std::uint64_t>(f.nodes.size()));
    for (const auto &node : f.nodes) {
        integer(node.id);
        byte(static_cast<std::uint8_t>(node.kind));
        type(node.type);
        for (const auto operand : node.operands) {
            integer(operand);
        }
        for (const auto value : node.immediate) {
            integer(value);
        }
        integer(node.index);
        byte(static_cast<std::uint8_t>(node.unary));
        byte(static_cast<std::uint8_t>(node.binary));
        if (node.kind == NodeKind::intrinsic) {
            byte(static_cast<std::uint8_t>(node.intrinsic));
        }
    }
    integer(static_cast<std::uint64_t>(f.blocks.size()));
    for (const auto &block : f.blocks) {
        integer(block.id);
        integer(static_cast<std::uint64_t>(block.statements.size()));
        for (const auto &statement : block.statements) {
            byte(static_cast<std::uint8_t>(statement.kind));
            for (const auto operand : statement.operands) {
                integer(operand);
            }
            integer(statement.body);
            integer(statement.else_body);
            integer(statement.index);
        }
    }
    return hash;
}

} // namespace runes::ir
