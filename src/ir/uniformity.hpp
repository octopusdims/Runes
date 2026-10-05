#pragma once

#include <runes/ir.hpp>
#include <runes/ir/collective.hpp>

namespace runes::ir::detail {

// Inspect validated entry IR, after Callable expansion. The conservative scan
// also counts unreachable nested blocks until preparation removes them.
[[nodiscard]] inline bool has_nested_barriers(const Function &function) noexcept {
    for (const auto &block : function.blocks) {
        if (block.id == function.entry_block) continue;
        for (const auto &statement : block.statements) {
            if (statement.kind == StatementKind::barrier || statement.kind == StatementKind::tile_dot) return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool requires_full_threadgroups(const Function &function) noexcept {
    return !function.tile_dots.empty() || has_nested_barriers(function) || has_collectives(function);
}

} // namespace runes::ir::detail
