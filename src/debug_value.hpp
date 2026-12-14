#pragma once

#include <runes/core/type.hpp>
#include <bit>
#include <iomanip>
#include <sstream>

namespace runes::detail {
inline std::string format_debug_value(Type type, const std::uint32_t *words) {
    std::ostringstream out;
    out << std::setprecision(9);
    if (type.scalar_count() > 1) out << '(';
    for (unsigned i = 0; i < type.scalar_count(); ++i) {
        if (i) out << ", ";
        const auto word = words[(i / type.lanes) * type.column_stride() + (i % type.lanes)];
        switch (type.scalar) {
        case ScalarKind::f32: out << std::bit_cast<float>(word); break;
        case ScalarKind::i32: out << std::bit_cast<std::int32_t>(word); break;
        case ScalarKind::u32: out << word; break;
        case ScalarKind::bool_: out << (word ? "true" : "false"); break;
        default: return "<unknown>";
        }
    }
    if (type.scalar_count() > 1) out << ')';
    return out.str();
}
} // namespace runes::detail
