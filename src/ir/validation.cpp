#include "validation_stages.hpp"
#include "uniformity.hpp"

namespace runes::ir {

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
