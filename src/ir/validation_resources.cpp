#include "validation_stages.hpp"
#include "core/program_validation.hpp"

namespace runes::ir::validation {
using Rules = runes::detail::ProgramRules<Function, Node, Statement>;

std::expected<void, Error> validate_resource_metadata(const Function &f) {
    return Rules::validate_resource_metadata(f);
}

std::expected<void, Error> validate_node_resources(const Function &f, const Node &node) {
    return Rules::validate_node_resources(f, node);
}

std::expected<void, Error> validate_statement_resources(const Function &f, const Statement &statement) {
    return Rules::validate_statement_resources(f, statement);
}

} // namespace runes::ir::validation
