#pragma once

#include <compare>
#include <optional>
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

// A resource access must identify an actual field, never record padding or a
// differently typed alias. Whole-record accesses use offset zero.
[[nodiscard]] constexpr std::optional<std::size_t> storage_component(Type record, Type field, std::size_t offset) {
    if (offset == 0 && record == field) return 0;
    if (!record.is_aggregate()) return {};
    std::size_t component = 0;
    for (std::size_t i = 0; i < record.aggregate->member_count(); ++i) {
        const auto start = record.aggregate->member_offset(i);
        const auto &member = record.aggregate->member_type(i);
        if (offset >= start && offset - start < member.size)
            if (const auto found = storage_component(type_from_layout(member), field, offset - start))
                return component + *found;
        component += member.scalar_count;
    }
    return {};
}

[[nodiscard]] constexpr bool storage_member(Type record, Type field, std::size_t offset) {
    return storage_component(record, field, offset).has_value();
}

struct ScalarLayout {
    ScalarKind kind{ScalarKind::void_};
    std::size_t offset{};
};

// Semantic component indices exclude all padding, while offsets address the
// canonical device record. Both facts and backend constants use this mapping.
[[nodiscard]] constexpr ScalarLayout component_layout(Type type, std::size_t component) {
    if (component >= type.scalar_count()) return {};
    if (!type.is_aggregate())
        return {type.scalar, (component / type.lanes * type.column_stride() + component % type.lanes) * 4};
    for (std::size_t i = 0; i < type.aggregate->member_count(); ++i) {
        const auto &member = type.aggregate->member_type(i);
        if (component < member.scalar_count) {
            auto result = component_layout(type_from_layout(member), component);
            result.offset += type.aggregate->member_offset(i);
            return result;
        }
        component -= member.scalar_count;
    }
    return {};
}

} // namespace runes::ir
