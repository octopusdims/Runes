#include "validation_stages.hpp"
#include "uniformity.hpp"
#include <algorithm>
#include <unordered_set>

namespace runes::ir {

namespace {
auto invalid(std::string message, SourceLocation where = {}) {
    return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = std::move(message),
                                 .location = std::move(where)});
}

// A node may belong to several expression DAGs. Check it once per function
// using the function index as a stamp, without clearing the arena per helper.
class DeviceFunctionUses {
    const Function &f;
    std::vector<std::size_t> slots, visited;
    std::vector<NodeId> pending;

  public:
    explicit DeviceFunctionUses(const Function &function)
        : f{function}, slots(f.parameters.size(), f.module.functions.size()),
          visited(f.nodes.size(), f.module.functions.size()) {}

    std::expected<void, Error> begin(std::size_t owner) {
        for (const auto slot : f.module.functions[owner].resources) {
            if (slot >= slots.size() || slots[slot] == owner)
                return invalid("invalid or duplicate device function resource");
            slots[slot] = owner;
        }
        return {};
    }

    // Global resource checks establish kind, access and index validity.
    // Every slot used here must also be present in this helper's signature.
    std::expected<void, Error> check(std::size_t owner, const Statement &statement) {
        if ((statement.kind == StatementKind::buffer_write || statement.kind == StatementKind::texture_write) &&
            slots[statement.index] != owner)
            return invalid("device function writes an undeclared resource", statement.location);
        if (statement.kind == StatementKind::call) {
            const auto &site = f.module.calls[statement.index];
            for (const auto slot : f.module.functions[site.function].resources)
                if (slots[slot] != owner)
                    return invalid("device function is missing a callee resource", statement.location);
            pending.insert(pending.end(), site.arguments.begin(), site.arguments.end());
        }
        for (const auto id : statement.operands)
            if (id != invalid_node) pending.push_back(id);
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            if (visited[id] == owner) continue;
            visited[id] = owner;
            const auto &node = f.node(id);
            switch (node.kind) {
            case NodeKind::dispatch_id:
            case NodeKind::dispatch_size:
            case NodeKind::thread_id:
            case NodeKind::threadgroup_id:
            case NodeKind::threadgroup_size:
            case NodeKind::private_read:
                return invalid("device function cannot read entry builtins or private arrays", node.location);
            case NodeKind::texture_sample_level:
                if (slots[node.immediate[0]] != owner)
                    return invalid("device function uses an undeclared sampler", node.location);
                [[fallthrough]];
            case NodeKind::texture_read:
            case NodeKind::texture_size:
            case NodeKind::buffer_read:
            case NodeKind::buffer_size:
            case NodeKind::uniform_read:
            case NodeKind::atomic_fetch_add:
            case NodeKind::trace_closest:
            case NodeKind::trace_occluded:
                if (slots[node.index] != owner)
                    return invalid("device function uses an undeclared resource", node.location);
                break;
            default:
                break;
            }
            for (const auto operand : node.operands)
                if (operand != invalid_node) pending.push_back(operand);
        }
        return {};
    }
};

// Function IDs follow a postorder traversal. This also rules out indirect
// cycles without recursing through an untrusted call graph during validation.
std::expected<void, Error> validate_module(const Function &f, std::vector<bool> &active) {
    const auto &module = f.module;
    if (!module.functions.empty()) {
        if (f.entry != EntryKind::compute || !f.shared_allocations.empty() || !f.tile_dots.empty() ||
            has_subgroup_nodes(f))
            return invalid("device functions require a compute entry without shared storage or subgroup operations");
        if (std::any_of(f.private_allocations.begin(), f.private_allocations.end(),
                        [](const auto &a) { return a.element_type.is_aggregate(); }))
            return invalid("device functions require flattened private allocations");
    }
    for (const auto &fn : module.functions) {
        if (fn.entry_block >= f.blocks.size() || fn.value_count > fn.parameters.size() ||
            fn.reference_count > fn.parameters.size() - fn.value_count)
            return invalid("invalid device function signature");
        for (std::size_t i = 0; i < fn.parameters.size(); ++i) {
            const auto p = fn.parameters[i];
            if (p >= f.nodes.size() || f.node(p).kind != NodeKind::local)
                return invalid("device function formal must be a local");
            if (i >= fn.value_count && f.node(p).immutable)
                return invalid("device function writeback formal must be mutable", f.node(p).location);
        }
        if (auto result = detail::validate_block(f, fn.entry_block, 0, active); !result) return result;
    }
    for (const auto &site : module.calls) {
        if (site.function >= module.functions.size()) return invalid("invalid call target");
        const auto &fn = module.functions[site.function];
        if (site.arguments.size() != fn.parameters.size()) return invalid("device call arity mismatch");
        std::unordered_set<NodeId> targets;
        for (std::size_t i = 0; i < site.arguments.size(); ++i) {
            const auto arg = site.arguments[i];
            if (arg >= f.nodes.size() || f.node(arg).type != f.node(fn.parameters[i]).type)
                return invalid("device call argument type mismatch");
            const auto &node = f.node(arg);
            if (i >= fn.value_count &&
                (node.kind != NodeKind::local || node.immutable || !targets.insert(arg).second))
                return invalid("device call requires distinct mutable writeback locations", node.location);
        }
    }
    // Check incoming edges even when a direct IR producer did not build
    // the module with the DSL translator.
    for (const auto &b : f.blocks)
        for (const auto &s : b.statements)
            if (s.kind == StatementKind::call &&
                (s.index >= module.calls.size() || s.body != invalid_block || s.else_body != invalid_block ||
                 s.byte_offset != 0 || std::any_of(s.operands.begin(), s.operands.end(),
                                                   [](NodeId id) { return id != invalid_node; })))
                return invalid("invalid call statement", s.location);

    if (module.functions.empty()) return {};
    DeviceFunctionUses uses{f};
    std::vector<unsigned> depths(module.functions.size(), 1);
    std::vector<bool> claimed(f.blocks.size());
    for (std::size_t i = 0; i <= module.functions.size(); ++i) {
        const bool entry = i == module.functions.size();
        if (!entry) {
            if (auto result = uses.begin(i); !result) return result;
        }
        std::vector<BlockId> pending{entry ? f.entry_block : module.functions[i].entry_block};
        while (!pending.empty()) {
            const auto block = pending.back();
            pending.pop_back();
            if (claimed[block]) return invalid("device function block has multiple owners");
            claimed[block] = true;
            for (const auto &s : f.block(block).statements) {
                if (s.kind == StatementKind::barrier || (!entry && (s.kind == StatementKind::return_ ||
                                                                    s.kind == StatementKind::private_write)))
                    return invalid("invalid device call control flow or storage", s.location);
                if (s.kind == StatementKind::call) {
                    const auto id = module.calls[s.index].function;
                    if (id >= i) return invalid("recursive or unordered device call", s.location);
                    if (!entry) {
                        depths[i] = std::max(depths[i], depths[id] + 1);
                        if (depths[i] > 64) return invalid("device call depth exceeds 64", s.location);
                    }
                }
                if (!entry) {
                    if (auto result = uses.check(i, s); !result) return result;
                }
                if (s.body != invalid_block) pending.push_back(s.body);
                if (s.else_body != invalid_block) pending.push_back(s.else_body);
            }
        }
    }
    return {};
}
} // namespace

std::expected<void, Error> validate(const Function &f) {
    if (f.blocks.empty() || f.entry_block >= f.blocks.size()) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_program, .message = "function has no valid entry block"});
    }
    if ((f.entry == EntryKind::compute && (f.dimensions < 1u || f.dimensions > 3u)) ||
        (f.entry != EntryKind::compute && f.dimensions != 0u)) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_program, .message = "entry point has invalid dimensionality"});
    }
    if (f.block_size && (f.entry != EntryKind::compute || !valid_block_size(*f.block_size, f.dimensions))) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "invalid kernel block size"});
    }
    for (std::size_t i = 0; i < f.blocks.size(); ++i) {
        if (f.blocks[i].id != i) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_program, .message = "block ids are not stable and contiguous"});
        }
    }
    if (auto result = detail::validate_resource_metadata(f); !result) {
        return result;
    }
    if (!f.shared_allocations.empty() && f.entry != EntryKind::compute) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_program, .message = "shared memory is only valid in compute kernels"});
    }
    std::vector<NodeId> collective_nodes;
    for (std::size_t i = 0; i < f.nodes.size(); ++i) {
        if (f.nodes[i].id != i) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "node ids are not stable and contiguous",
                                         .node_id = static_cast<std::uint32_t>(i)});
        }
        for (auto operand : f.nodes[i].operands) {
            if (operand != invalid_node && operand >= f.nodes.size()) {
                return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                             .message = "node references an invalid operand",
                                             .location = f.nodes[i].location,
                                             .node_id = static_cast<std::uint32_t>(i)});
            }
        }
        const auto &node = f.nodes[i];
        if (!f.module.functions.empty() && node.type.is_aggregate())
            return invalid("device functions require flattened value types", node.location);
        if (auto result = detail::validate_node_types(f, node); !result) {
            return result;
        }
        if (auto result = detail::validate_node_resources(f, node); !result) {
            return result;
        }
        switch (node.kind) {
        case NodeKind::stage_input:
        case NodeKind::vertex_id:
        case NodeKind::instance_id:
            if (f.entry == EntryKind::compute) {
                return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                             .message = "raster input used in a compute kernel",
                                             .location = node.location,
                                             .node_id = node.id});
            }
            break;
        case NodeKind::subgroup_sum:
            collective_nodes.push_back(node.id);
            [[fallthrough]];
        case NodeKind::subgroup_size:
        case NodeKind::subgroup_lane_id:
        case NodeKind::dispatch_id:
        case NodeKind::dispatch_size:
        case NodeKind::thread_id:
        case NodeKind::threadgroup_id:
        case NodeKind::threadgroup_size:
            if (f.entry != EntryKind::compute) {
                return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                             .message = "compute builtin used in a raster stage",
                                             .location = node.location,
                                             .node_id = node.id});
            }
            break;
        default:
            break;
        }
    }
    std::vector<bool> active(f.blocks.size(), false);
    const Statement *barrier = nullptr;
    const Statement *kernel_return = nullptr;
    for (const auto &block : f.blocks) {
        for (const auto &statement : block.statements) {
            if (statement.kind == StatementKind::barrier && barrier == nullptr) {
                barrier = &statement;
            }
            if (statement.kind == StatementKind::return_ && kernel_return == nullptr) {
                kernel_return = &statement;
            }
        }
    }
    const bool collective = !collective_nodes.empty();
    if ((barrier != nullptr || collective) && kernel_return != nullptr) {
        return std::unexpected(Error{
            .code = ErrorCode::divergent_barrier,
            .message = "early return is forbidden in kernels with barriers or subgroup collectives",
            .location = kernel_return->location,
        });
    }
    if (auto result = detail::validate_block(f, f.entry_block, 0u, active); !result) {
        return result;
    }
    if (auto result = validate_module(f, active); !result) return result;
    if (auto result = detail::validate_node_graph(f); !result) {
        return result;
    }
    if (auto result = detail::validate_scope(f, collective_nodes); !result) {
        return result;
    }
    // Preserve the legacy flat-barrier path, and avoid allocating any dataflow
    // state for the overwhelmingly common barrier-free graphics kernels.
    if (!collective && (barrier == nullptr || !detail::has_nested_barriers(f))) return {};
    return detail::validate_uniformity(f);
}

} // namespace runes::ir
