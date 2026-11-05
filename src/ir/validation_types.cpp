#include "validation_stages.hpp"
#include "core/program_validation.hpp"

namespace runes::ir::validation {
using Rules = runes::detail::ProgramRules<Function, Node, Statement>;

bool valid_layout(const DataLayout &layout, unsigned depth) noexcept { return Rules::valid_layout(layout, depth); }

std::expected<void, Error> validate_node_types(const Function &f, const Node &node) {
    return Rules::validate_node_types(f, node);
}

std::expected<void, Error> validate_statement_types(const Function &f, const Statement &statement) {
    return Rules::validate_statement_types(f, statement);
}

} // namespace runes::ir::validation
