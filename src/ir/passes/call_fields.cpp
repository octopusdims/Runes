#include "pass.hpp"
#include <algorithm>

namespace runes::ir::detail {

// Following initial cleanup, a flattened record update often ends with
// out.field = in.field for most fields. Keep these copies at the caller:
// rewriting the result declaration also lets cleanup propagate the copy.
PassResult forward_call_fields(PassContext &context) {
    auto &f = context.function;
    auto &module = f.module;
    const auto eligible = [](const DeviceFunction &fn) {
        return !fn.reference_count && fn.value_count >= 2 && fn.parameters.size() == 2ull * fn.value_count;
    };
    if (std::none_of(module.functions.begin(), module.functions.end(), eligible)) return {};

    // Only a single unconditional assignment may mention either formal.
    // Count operands in the whole arena, including other calls and nested blocks.
    std::vector<std::size_t> uses(f.nodes.size());
    const auto count = [&](NodeId id) {
        if (id != invalid_node) ++uses.at(id);
    };
    for (const auto &n : f.nodes)
        for (auto id : n.operands) count(id);
    for (const auto &site : module.calls)
        for (auto id : site.arguments) count(id);

    struct Site {
        CallSite *call;
        Statement *declarations;
    };
    std::vector<std::vector<Site>> sites(module.functions.size());
    std::vector<bool> seen(module.calls.size()), unsafe(module.functions.size());
    for (auto &block : f.blocks) {
        auto &body = block.statements;
        for (std::size_t i = 0; i < body.size(); ++i) {
            const auto &s = body[i];
            for (auto id : s.operands) count(id);
            if (s.kind != StatementKind::call) continue;
            auto &call = module.calls[s.index];
            const auto &fn = module.functions[call.function];
            if (!eligible(fn)) continue;
            // Direct IR can reuse one site at multiple points or write back
            // to existing locals. Only handle fresh, contiguous result slots.
            if (seen[s.index] || i < fn.value_count) {
                unsafe[call.function] = true;
                continue;
            }
            seen[s.index] = true;
            auto *decl = &body[i - fn.value_count];
            for (std::size_t k = 0; k < fn.value_count; ++k)
                if (decl[k].kind != StatementKind::declare_local ||
                    decl[k].operands[0] != call.arguments[fn.value_count + k] || decl[k].operands[1] != invalid_node)
                    unsafe[call.function] = true;
            sites[call.function].push_back({&call, decl});
        }
    }

    bool changed = false;
    // Functions are in callee-first order. Edits to this function's body
    // cannot invalidate a declaration used by a later function's callers.
    for (std::size_t i = 0; i < module.functions.size(); ++i) {
        auto &fn = module.functions[i];
        if (unsafe[i] || sites[i].empty()) continue;
        const auto n = fn.value_count;
        auto &body = f.block(fn.entry_block).statements;
        std::vector<bool> forward(n);
        std::erase_if(body, [&](const Statement &s) {
            if (s.kind != StatementKind::assign_local) return false;
            const auto dst = s.operands[0], src = s.operands[1];
            if (uses[dst] != 1 || uses[src] != 1) return false;
            const auto input = std::find(fn.parameters.begin(), fn.parameters.begin() + n, src);
            const auto k = static_cast<std::size_t>(input - fn.parameters.begin());
            if (k == n || fn.parameters[n + k] != dst) return false;
            for (const auto &site : sites[i]) {
                const auto &actual = f.node(site.call->arguments[k]);
                // Never move a read, a trapping expression, or a value
                // whose lifetime might start with a result declaration.
                if (actual.kind != NodeKind::constant && !(actual.kind == NodeKind::local && actual.immutable))
                    return false;
            }
            forward[k] = true;
            return true;
        });
        if (std::none_of(forward.begin(), forward.end(), [](bool flag) { return flag; })) continue;
        const auto compact = [&](std::vector<NodeId> &ids) {
            std::size_t write{};
            for (std::size_t k = 0; k < ids.size(); ++k)
                if (!forward[k % n]) ids[write++] = ids[k];
            ids.resize(write);
        };
        for (const auto &site : sites[i]) {
            for (std::size_t k = 0; k < n; ++k)
                if (forward[k]) site.declarations[k].operands[1] = site.call->arguments[k];
            compact(site.call->arguments);
        }
        compact(fn.parameters);
        fn.value_count = static_cast<std::uint32_t>(fn.parameters.size() / 2);
        context.statistics.forwarded_call_fields += n - fn.value_count;
        changed = true;
    }
    return {.changed = changed};
}
} // namespace runes::ir::detail
