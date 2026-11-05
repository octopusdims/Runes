#pragma once

#include <runes/autodiff/types.hpp>
#include <runes/ast/function.hpp>

namespace runes::ad::detail {
struct TransformRequest {
    Mode mode{Mode::jvp};
    TransformOptions options;
    runes::Type result_type{};
};
struct TransformResult {
    std::shared_ptr<const ast::Function> function;
    TransformReport report;
};
[[nodiscard]] std::expected<TransformResult, Error> transform(std::shared_ptr<const ast::Function>,
                                                              const TransformRequest &);
} // namespace runes::ad::detail
