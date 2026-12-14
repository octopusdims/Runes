#pragma once

#include <cstdint>

#include <vector>

namespace runes::detail {

// Structural containment after representation validation, not dynamic control flow.
// A constant-false branch and statements after return remain reachable with
// their block. The walk is iterative so a cyclic body link cannot recurse
// without bound; callers that already validated see no such cycle.
template <typename Program>
[[nodiscard]] inline std::vector<bool> structurally_reachable_blocks(const Program &function) {
    std::vector<bool> reachable(function.blocks.size());
    if (function.blocks.empty() || function.entry_block >= function.blocks.size()) return reachable;
    std::vector<std::uint32_t> pending;
    pending.push_back(function.entry_block);
    if constexpr (requires { function.module; })
        for (const auto &helper : function.module.functions) pending.push_back(helper.entry_block);
    while (!pending.empty()) {
        const auto id = pending.back();
        pending.pop_back();
        if (id == ~std::uint32_t{0} || id >= function.blocks.size() || reachable[id]) continue;
        reachable[id] = true;
        const auto &block = function.blocks[id];
        for (auto statement = block.statements.rbegin(); statement != block.statements.rend(); ++statement) {
            if (statement->else_body != ~std::uint32_t{0}) pending.push_back(statement->else_body);
            if (statement->body != ~std::uint32_t{0}) pending.push_back(statement->body);
        }
    }
    return reachable;
}

} // namespace runes::detail
