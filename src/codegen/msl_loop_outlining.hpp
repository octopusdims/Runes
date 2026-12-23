#pragma once

#include <runes/ir.hpp>
#include <runes/ir/collective.hpp>
#include <algorithm>
#include <iterator>
#include <set>
#include <utility>
#include <vector>

namespace runes::codegen::detail {

struct MslLoopOutline {
    const ir::Statement *statement{};
    std::size_t index{};
    std::vector<ir::NodeId> locals;
    std::set<std::uint32_t> parameters, private_arrays;
    std::set<ir::NodeKind> builtins;
    bool metadata{};
};

// Separate the execution of a buffer/private-array loop from its incoming
// state. On the tested Metal compiler, keeping the initialized state in the
// kernel's large loop makes GPU bounds instrumentation exceed its time limit.
// This is an emission boundary: IR, storage extents and evaluation order stay
// unchanged. Unsupported cross-boundary features retain ordinary emission.
inline std::vector<MslLoopOutline> msl_loop_outlines(const ir::Function &function) {
    if (function.private_allocations.empty() || !function.shared_allocations.empty() ||
        !function.tile_dots.empty()) return {};
    for (const auto &p : function.parameters)
        if (p.kind != ParameterKind::buffer && p.kind != ParameterKind::uniform && p.kind != ParameterKind::value)
            return {};
    for (const auto &n : function.nodes)
        if (n.kind == ir::NodeKind::atomic_fetch_add || n.kind == ir::NodeKind::trace_closest ||
            n.kind == ir::NodeKind::trace_occluded || ir::is_subgroup_node(n.kind)) return {};

    std::vector<MslLoopOutline> result;
    // Track the first top-level statement that can populate each array,
    // including stores inside a conditional or an earlier loop.
    std::vector<const ir::Statement *> first_write(function.private_allocations.size());
    for (const auto &loop : function.block(function.entry_block).statements) {
        const bool candidate = loop.kind == ir::StatementKind::for_ || loop.kind == ir::StatementKind::while_ ||
                               loop.kind == ir::StatementKind::loop;
        MslLoopOutline outline{.statement = &loop, .index = result.size()};
        std::set<ir::NodeId> used, declared;
        std::vector<ir::NodeId> pending;
        bool supported = true;
        const auto statement = [&](auto &&self, const ir::Statement &s) -> void {
            if (s.kind == ir::StatementKind::private_write && s.index < first_write.size() && !first_write[s.index])
                first_write[s.index] = &loop;
            for (const auto block : {s.body, s.else_body})
                if (block != ir::invalid_block)
                    for (const auto &child : function.block(block).statements) self(self, child);
            if (!candidate) return;
            if (s.kind == ir::StatementKind::return_ || s.kind == ir::StatementKind::barrier ||
                s.kind == ir::StatementKind::tile_dot) supported = false;
            if (s.kind == ir::StatementKind::declare_local || s.kind == ir::StatementKind::for_)
                declared.insert(s.operands[0]);
            if (s.kind == ir::StatementKind::buffer_write) outline.parameters.insert(s.index);
            if (s.kind == ir::StatementKind::call) {
                const auto &site = function.module.calls[s.index];
                pending.insert(pending.end(), site.arguments.begin(), site.arguments.end());
                const auto &resources = function.module.functions[site.function].resources;
                if (!resources.empty()) outline.metadata = true;
                for (const auto index : resources)
                    if (function.parameters[index].kind != ParameterKind::value) outline.parameters.insert(index);
            }
            if (s.kind == ir::StatementKind::private_write) outline.private_arrays.insert(s.index);
            for (const auto id : s.operands)
                if (id != ir::invalid_node) pending.push_back(id);
        };
        statement(statement, loop);
        if (!candidate) continue;
        std::vector<bool> visited(function.nodes.size());
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            if (id >= function.nodes.size()) { supported = false; continue; }
            if (visited[id]) continue;
            visited[id] = true;
            const auto &n = function.node(id);
            switch (n.kind) {
            case ir::NodeKind::local:
                used.insert(id);
                break;
            case ir::NodeKind::buffer_read:
            case ir::NodeKind::uniform_read:
                if (function.parameters[n.index].kind == ParameterKind::value)
                    outline.metadata = true;
                else
                    outline.parameters.insert(n.index);
                break;
            case ir::NodeKind::private_read:
                // Apple M4 can read zeros through an outlined thread float
                // array reference even with a volatile load temporary. Keep
                // dynamic reads of previously populated arrays in the caller.
                if (n.index < first_write.size() && first_write[n.index] && first_write[n.index] != &loop &&
                    n.type == runes::type_of<float>() &&
                    function.node(n.operands[0]).kind != ir::NodeKind::constant)
                    supported = false;
                outline.private_arrays.insert(n.index);
                break;
            case ir::NodeKind::buffer_size:
            case ir::NodeKind::dispatch_size:
                outline.metadata = true;
                break;
            case ir::NodeKind::dispatch_id:
            case ir::NodeKind::thread_id:
            case ir::NodeKind::threadgroup_id:
            case ir::NodeKind::threadgroup_size:
                outline.builtins.insert(n.kind);
                break;
            default:
                break;
            }
            for (const auto operand : n.operands)
                if (operand != ir::invalid_node) pending.push_back(operand);
        }
        if (!supported || outline.private_arrays.empty()) continue;
        std::set_difference(used.begin(), used.end(), declared.begin(), declared.end(),
                            std::back_inserter(outline.locals));
        result.push_back(std::move(outline));
    }
    return result;
}

inline const char *msl_outline_builtin(ir::NodeKind kind) {
    switch (kind) {
    case ir::NodeKind::dispatch_id: return "runes_dispatch_id";
    case ir::NodeKind::thread_id: return "runes_thread_id";
    case ir::NodeKind::threadgroup_id: return "runes_threadgroup_id";
    case ir::NodeKind::threadgroup_size: return "runes_threadgroup_size";
    default: return "";
    }
}

} // namespace runes::codegen::detail
