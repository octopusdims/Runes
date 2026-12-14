#pragma once
#include "context.hpp"
#include "debug_value.hpp"

namespace runes::interpreter::detail {
inline void trace_value(const LaneContext &context, const SourceLocation &location, const char *operation,
                        std::uint32_t target, const Value &value, const Value *index = nullptr) {
    context.trace->record({context.global_id, location, operation, target,
                           index ? runes::detail::format_debug_value(index->type, index->words.data()) : "",
                           runes::detail::format_debug_value(value.type, value.words.data())});
}
inline void trace_branch(const LaneContext &context, const ir::Statement &statement, bool taken) {
    context.trace->record({context.global_id, statement.location, "branch", statement.operands[0], {},
                           taken ? "true" : "false"});
}
} // namespace runes::interpreter::detail
