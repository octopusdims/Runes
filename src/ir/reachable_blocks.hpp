#pragma once

#include <runes/ir.hpp>

#include <vector>

namespace runes::ir {

// Structural containment after ir::validate(), not dynamic control flow.
// A constant-false branch and statements after return remain reachable with
// their block. The walk is iterative so a cyclic body link cannot recurse
// without bound; callers that already validated see no such cycle.
template <typename Program>
[[nodiscard]] inline std::vector<bool> structurally_reachable_blocks(const Program &function) {
    std::vector<bool> reachable(function.blocks.size());
    if (function.blocks.empty() || function.entry_block >= function.blocks.size()) return reachable;
    std::vector<BlockId> pending;
    pending.push_back(function.entry_block);
    while (!pending.empty()) {
        const auto id = pending.back();
        pending.pop_back();
        if (id == invalid_block || id >= function.blocks.size() || reachable[id]) continue;
        reachable[id] = true;
        const auto &block = function.blocks[id];
        for (auto statement = block.statements.rbegin(); statement != block.statements.rend(); ++statement) {
            if (statement->else_body != invalid_block) pending.push_back(statement->else_body);
            if (statement->body != invalid_block) pending.push_back(statement->body);
        }
    }
    return reachable;
}

} // namespace runes::ir
