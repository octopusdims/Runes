#pragma once

#include <runes/autodiff/types.hpp>
#include <runes/ir/recorded_function.hpp>

namespace runes::ad::detail {
struct TransformRequest {
    Mode mode{Mode::jvp};
    TransformOptions options;
    runes::Type result_type{};
};
struct TransformProduct {
    std::shared_ptr<const ir::RecordedFunction> recorded;
    TransformReport report;
};
[[nodiscard]] std::expected<TransformProduct, Error> transform_recorded(std::shared_ptr<const ir::RecordedFunction>,
                                                                        const TransformRequest &);
} // namespace runes::ad::detail
