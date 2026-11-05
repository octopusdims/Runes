#pragma once
#include <runes/ast/function.hpp>
#include <utility>

namespace runes::ast::detail {
struct Failure {
    Error error;
};
[[noreturn]] inline void fail(std::string message, SourceLocation location = {},
                              ErrorCode code = ErrorCode::invalid_program) {
    throw Failure{Error{.code = code, .message = std::move(message), .location = std::move(location)}};
}
class StatementPayloads {
    const Function &function;

  public:
    struct Payload {
        const Call *call{};
        const Return *returned{};
    };
    explicit StatementPayloads(const Function &function) : function{function} {}
    Payload at(BlockId block, std::size_t index) const {
        const auto &statement = function.block(block).statements.at(index);
        if (statement.kind == StatementKind::call) {
            if (statement.index >= function.calls.size())
                fail("call statement has an invalid payload", statement.location);
            return {&function.calls[statement.index], nullptr};
        }
        if (statement.kind == StatementKind::return_values) {
            if (statement.index >= function.returns.size())
                fail("return statement has an invalid payload", statement.location);
            return {nullptr, &function.returns[statement.index]};
        }
        return {};
    }
};
} // namespace runes::ast::detail
