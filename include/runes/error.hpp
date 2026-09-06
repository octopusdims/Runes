#pragma once

#include <cstdint>
#include <limits>
#include <source_location>
#include <string>
#include <string_view>

namespace runes {

enum class ErrorCode : std::uint8_t {
    invalid_program,
    type_mismatch,
    invalid_control_flow,
    invalid_binding,
    out_of_bounds,
    divergent_barrier,
    backend_unavailable,
    compilation_failed,
    execution_failed,
    unsupported,
};

struct SourceLocation {
    std::string file;
    std::uint_least32_t line{0};
    std::uint_least32_t column{0};
    std::string function;

    [[nodiscard]] static SourceLocation current(
        const std::source_location &where = std::source_location::current()) {
        return SourceLocation{
            .file = where.file_name(),
            .line = where.line(),
            .column = where.column(),
            .function = where.function_name(),
        };
    }
};

struct Error {
    ErrorCode code{ErrorCode::invalid_program};
    std::string message;
    SourceLocation location;
    std::uint32_t node_id{std::numeric_limits<std::uint32_t>::max()};
    std::string generated_source;

    [[nodiscard]] std::string describe() const;
};

} // namespace runes
