#pragma once
#include <runes/ir/translators/ast_to_ir.hpp>

namespace runes::ir::translation {
[[nodiscard]] Node translate_node(const ast::Node &);
[[nodiscard]] Statement translate_statement(const ast::Statement &);
[[nodiscard]] StageMetrics measure(const ast::Function &);
[[nodiscard]] std::shared_ptr<const ast::Function> lower_aggregates(const std::shared_ptr<const ast::Function> &);
[[nodiscard]] EntryLayout entry_layout(const ast::Function &, const EntryLayout *);
} // namespace runes::ir::translation
