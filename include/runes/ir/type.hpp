#pragma once

#include <compare>
#include <string>
#include <runes/struct.hpp>

namespace runes::ir {

enum class ScalarKind : std::uint8_t { void_, bool_, i32, u32, f32 };

struct Type {
    ScalarKind scalar{ScalarKind::void_};
    std::uint8_t lanes{1};
    std::uint8_t columns{1};
    const DataLayout *aggregate{};

    [[nodiscard]] constexpr bool is_aggregate() const noexcept { return aggregate != nullptr; }
    [[nodiscard]] constexpr bool is_void() const noexcept { return !aggregate && scalar == ScalarKind::void_; }
    [[nodiscard]] constexpr bool is_bool() const noexcept { return !aggregate && scalar == ScalarKind::bool_; }
    [[nodiscard]] constexpr bool is_integer() const noexcept {
        return !aggregate && (scalar == ScalarKind::i32 || scalar == ScalarKind::u32);
    }
    [[nodiscard]] constexpr bool is_scalar() const noexcept { return !aggregate && lanes == 1 && columns == 1; }
    [[nodiscard]] constexpr bool is_vector() const noexcept { return !aggregate && lanes > 1 && columns == 1; }
    [[nodiscard]] constexpr bool is_matrix() const noexcept { return !aggregate && columns > 1; }
    [[nodiscard]] constexpr std::size_t scalar_count() const noexcept {
        return aggregate ? aggregate->scalar_count : static_cast<std::size_t>(lanes) * columns;
    }
    [[nodiscard]] constexpr std::size_t column_stride() const noexcept { return lanes == 3 ? 4 : lanes; }
    [[nodiscard]] constexpr std::size_t storage_scalar_count() const noexcept {
        return aggregate ? aggregate->size / 4 : column_stride() * columns;
    }
    [[nodiscard]] constexpr std::strong_ordering operator<=>(const Type &other) const {
        if (auto order = scalar <=> other.scalar; order != 0) return order;
        if (auto order = lanes <=> other.lanes; order != 0) return order;
        if (auto order = columns <=> other.columns; order != 0) return order;
        if (auto order = is_aggregate() <=> other.is_aggregate(); order != 0) return order;
        return aggregate ? compare_layout(*aggregate, *other.aggregate) : std::strong_ordering::equal;
    }
    [[nodiscard]] constexpr bool operator==(const Type &other) const { return (*this <=> other) == 0; }
    [[nodiscard]] std::string to_string() const;
    [[nodiscard]] std::size_t size_bytes() const;
};

[[nodiscard]] constexpr Type type_from_layout(const DataLayout &layout) {
    if (layout.is_aggregate()) return {ScalarKind::void_, 1, 1, &layout};
    const auto scalar = layout.kind == DataKind::boolean ? ScalarKind::bool_
                        : layout.kind == DataKind::i32   ? ScalarKind::i32
                        : layout.kind == DataKind::u32   ? ScalarKind::u32
                                                         : ScalarKind::f32;
    return {scalar, layout.lanes, layout.columns};
}

template <typename T> [[nodiscard]] consteval Type type_of() {
    using U = std::remove_cv_t<T>;
    if constexpr (std::is_void_v<U>)
        return {};
    else {
        static_assert(DataType<U>, "Type is not representable in Runes IR");
        return type_from_layout(data_layout<U>());
    }
}

} // namespace runes::ir
