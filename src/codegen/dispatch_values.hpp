#pragma once

#include <runes/ir.hpp>
#include <cstdint>
#include <expected>
#include <limits>

namespace runes::codegen::detail {

// Each value has its own canonical layout (including padded vector lanes and
// 32-bit booleans). Both targets load individual words, so adjacent values
// need no extra alignment. Metadata starts with the extent and a size table.
inline std::expected<std::uint32_t, Error> dispatch_value_words(const ir::Function &function) {
    constexpr auto limit = std::numeric_limits<std::uint32_t>::max() / 4u;
    std::size_t words{};
    for (const auto &parameter : function.parameters) {
        if (parameter.kind != ParameterKind::value) continue;
        if (function.entry != EntryKind::compute)
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "dispatch values require a compute kernel"});
        const auto count = parameter.element_type.storage_scalar_count();
        if (count > limit - words || words + count + 4 + function.parameters.size() > limit)
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "dispatch values exceed 32-bit metadata addressing"});
        words += count;
    }
    return static_cast<std::uint32_t>(words);
}

} // namespace runes::codegen::detail
