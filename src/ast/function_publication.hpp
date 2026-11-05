#pragma once
#include <runes/ast/function.hpp>
#include <algorithm>

namespace runes::ast::detail {
// Build-only ownership boundary. The producer must exclusively own the mutable
// construction graph and expose only const borrows. Public mutable AST inputs
// must not use this path. Publication consumes all construction storage.
struct FunctionPublication {
    static std::expected<std::shared_ptr<const Function>, Error> finish(Function &source) {
        if (auto valid = validate(source); !valid) return std::unexpected(valid.error());
        const auto immutable_graph = std::all_of(source.calls.begin(), source.calls.end(),
                                                 [](const Call &call) { return call.callee->_publication.validated; });
        return std::make_shared<const Function>(Function::PublicationKey{}, std::move(source), immutable_graph);
    }
};
} // namespace runes::ast::detail
