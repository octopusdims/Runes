#pragma once

#include <runes/autodiff/types.hpp>
#include <runes/ast/function.hpp>

namespace runes::ad::detail {
struct TransformRequest {
    Mode mode{Mode::jvp};
    TransformOptions options;
    runes::Type result_type{};
};
struct TransformProduct {
    std::shared_ptr<const ast::Function> recorded;
    TransformReport report;
};
[[nodiscard]] std::expected<TransformProduct, Error> transform_recorded(std::shared_ptr<const ast::Function>,
                                                                        const TransformRequest &);
} // namespace runes::ad::detail
