#pragma once
#include <runes/ir/translators/ast2ir.hpp>

namespace runes::ir::translation {
[[nodiscard]] Node translate_node(const ast::Expression &);
[[nodiscard]] Statement translate_statement(const ast::Statement &);
[[nodiscard]] StageMetrics measure(const ast::Function &);
[[nodiscard]] EntryLayout entry_layout(const ast::Function &, const EntryLayout *);
} // namespace runes::ir::translation
