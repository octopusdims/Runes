#pragma once

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include <runes/math/types.hpp>

namespace runes {

// Registration describes ordinary host data and does not depend on the DSL,
// runtime, or a device. Field order is the declaration's device ABI order.
template <typename T> struct struct_traits;

template <typename Owner, typename T> struct StructMember {
    using owner_type = Owner;
    using value_type = T;
    std::string_view name;
    T Owner::*pointer;
};

template <typename T>
concept RegisteredStruct = requires { struct_traits<T>::members; };

namespace detail {
template <typename T> struct tuple_data : std::false_type {};
template <typename... T> struct tuple_data<std::tuple<T...>> : std::true_type {};
template <typename T> struct fixed_array : std::false_type {};
template <typename T, std::size_t N> struct fixed_array<std::array<T, N>> : std::true_type {
    using element_type = T;
    static constexpr std::size_t size = N;
};
template <typename T, std::size_t N> struct fixed_array<T[N]> : fixed_array<std::array<T, N>> {};

template <typename T> consteval bool data_type() {
    if constexpr (!std::same_as<T, std::remove_cv_t<T>>) {
        return false;
    } else if constexpr (is_vec_v<T>) {
        using S = typename is_vec<T>::scalar_type;
        return std::same_as<S, bool> || std::same_as<S, std::int32_t> || std::same_as<S, std::uint32_t> ||
               std::same_as<S, float>;
    } else if constexpr (DslPrimitive<T>) {
        return true;
    } else if constexpr (fixed_array<T>::value) {
        return fixed_array<T>::size > 0 && data_type<typename fixed_array<T>::element_type>();
    } else if constexpr (tuple_data<T>::value) {
        return []<typename... U>(std::type_identity<std::tuple<U...>>) {
            return (data_type<U>() && ...);
        }(std::type_identity<T>{});
    } else if constexpr (RegisteredStruct<T>) {
        return std::is_standard_layout_v<T> && std::is_trivially_copyable_v<T> && !std::is_union_v<T> &&
               std::tuple_size_v<decltype(struct_traits<T>::members)> > 0 &&
               std::apply([](auto... member) { return (data_type<typename decltype(member)::value_type>() && ...); },
                          struct_traits<T>::members);
    } else {
        return false;
    }
}
} // namespace detail

template <typename T>
concept DataType = detail::data_type<T>();
template <typename T>
concept AggregateType = DataType<T> && !DslPrimitive<T>;

// One semantic traversal for registered records, tuples and fixed arrays.
// Callers see references to fields, never the host object's padding bytes.
template <typename T, typename F>
    requires AggregateType<std::remove_cvref_t<T>>
constexpr void for_each_field(T &&value, F &&visit) {
    using U = std::remove_cvref_t<T>;
    std::size_t index = 0;
    if constexpr (RegisteredStruct<U>) {
        std::apply([&](auto... member) { (visit(index++, value.*member.pointer), ...); }, struct_traits<U>::members);
    } else if constexpr (detail::tuple_data<U>::value) {
        std::apply([&](auto &...field) { (visit(index++, field), ...); }, value);
    } else {
        for (auto &field : value) visit(index++, field);
    }
}

template <RegisteredStruct T, typename F> constexpr void for_each_member(F &&f) {
    std::apply([&](const auto &...member) { (f(member), ...); }, struct_traits<T>::members);
}

template <RegisteredStruct T, auto Pointer> consteval std::size_t member_index() {
    std::size_t index = 0;
    std::size_t result = std::tuple_size_v<decltype(struct_traits<T>::members)>;
    for_each_member<T>([&](auto member) {
        if constexpr (std::same_as<decltype(member.pointer), decltype(Pointer)>) {
            if (member.pointer == Pointer) result = index;
        }
        ++index;
    });
    if (result == index) throw "member is not registered with RUNES_STRUCT";
    return result;
}

enum class DataKind : std::uint8_t { boolean, i32, u32, f32, array, structure };
struct DataLayout;
struct FieldLayout {
    std::string_view name;
    const DataLayout *type;
    std::size_t offset;
};

// Primitive shapes use the existing Runes word ABI. Inside arrays/structures
// bool components occupy four bytes; host bool objects are converted on upload.
// No host offsetof(), padding bytes, RTTI, or resource handles enter this ABI.
struct DataLayout {
    DataKind kind;
    std::size_t size;
    std::size_t alignment;
    std::size_t scalar_count;
    std::uint8_t lanes{1};
    std::uint8_t columns{1};
    std::string_view name{};
    std::span<const FieldLayout> fields{};
    const DataLayout *element{};
    std::size_t extent{};

    [[nodiscard]] constexpr bool is_aggregate() const noexcept {
        return kind == DataKind::array || kind == DataKind::structure;
    }
    [[nodiscard]] constexpr std::size_t member_count() const noexcept {
        return kind == DataKind::array ? extent : fields.size();
    }
    [[nodiscard]] constexpr const DataLayout &member_type(std::size_t i) const {
        if (i >= member_count()) throw "Runes field index is out of bounds";
        return kind == DataKind::array ? *element : *fields[i].type;
    }
    [[nodiscard]] constexpr std::size_t member_offset(std::size_t i) const {
        if (i >= member_count()) throw "Runes field index is out of bounds";
        return kind == DataKind::array ? i * element->size : fields[i].offset;
    }
};

template <DataType T> [[nodiscard]] consteval const DataLayout &data_layout();

namespace detail {
[[nodiscard]] constexpr std::size_t aligned_size(std::size_t size, std::size_t alignment) {
    if (size > std::numeric_limits<std::size_t>::max() - (alignment - 1)) throw "Runes data layout alignment overflow";
    return (size + alignment - 1) / alignment * alignment;
}
[[nodiscard]] constexpr std::size_t repeated_size(std::size_t size, std::size_t count) {
    if (count > std::numeric_limits<std::uint32_t>::max() / size)
        throw "Runes data layout exceeds the 32-bit byte-offset limit";
    return size * count;
}

template <DataType T> struct DataLayoutStorage {
    static consteval auto make_fields() {
        if constexpr (RegisteredStruct<T>) {
            constexpr auto count = std::tuple_size_v<decltype(struct_traits<T>::members)>;
            std::array<FieldLayout, count> result{};
            std::size_t offset = 0, index = 0;
            for_each_member<T>([&](auto member) {
                const auto &type = data_layout<typename decltype(member)::value_type>();
                offset = aligned_size(offset, type.alignment);
                result[index++] = {member.name, &type, offset};
                offset += type.size;
            });
            return result;
        } else if constexpr (tuple_data<T>::value) {
            std::array<FieldLayout, std::tuple_size_v<T>> result{};
            std::size_t offset = 0;
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                const auto append = [&](std::size_t i, const DataLayout &type) {
                    offset = aligned_size(offset, type.alignment);
                    result[i] = {{}, &type, offset};
                    offset += type.size;
                };
                (append(I, data_layout<std::tuple_element_t<I, T>>()), ...);
            }(std::make_index_sequence<std::tuple_size_v<T>>{});
            return result;
        } else {
            return std::array<FieldLayout, 0>{};
        }
    }
    static constexpr auto fields = make_fields();

    // MSVC 19.44 can ICE on the recursive data_layout calls in a lambda initializer.
    static consteval DataLayout make_layout() {
        if constexpr (RegisteredStruct<T> || tuple_data<T>::value) {
            std::size_t size = 0, alignment = 4, scalars = 0;
            for (const auto &field : fields) {
                if (field.type->alignment > alignment) alignment = field.type->alignment;
                size = field.offset + field.type->size;
                scalars += field.type->scalar_count;
            }
            std::string_view name = "runes::Tuple";
            if constexpr (RegisteredStruct<T>) name = struct_traits<T>::name;
            return DataLayout{.kind = DataKind::structure,
                              .size = size == 0 ? 4 : aligned_size(size, alignment),
                              .alignment = alignment,
                              .scalar_count = scalars,
                              .name = name,
                              .fields = fields};
        } else if constexpr (fixed_array<T>::value) {
            const auto &element = data_layout<typename fixed_array<T>::element_type>();
            return DataLayout{.kind = DataKind::array,
                              .size = repeated_size(element.size, fixed_array<T>::size),
                              .alignment = element.alignment,
                              .scalar_count = element.scalar_count * fixed_array<T>::size,
                              .element = &element,
                              .extent = fixed_array<T>::size};
        } else if constexpr (is_vec_v<T>) {
            constexpr auto n = is_vec<T>::size;
            auto result = data_layout<typename is_vec<T>::scalar_type>();
            result.lanes = n;
            result.size = result.alignment = (n == 3 ? 4 : n) * 4;
            result.scalar_count = n;
            return result;
        } else if constexpr (is_float_matrix_v<T>) {
            constexpr auto n = is_float_matrix<T>::size;
            auto result = data_layout<FloatVec<n>>();
            result.columns = n;
            result.size *= n;
            result.alignment = 16;
            result.scalar_count *= n;
            return result;
        } else {
            constexpr auto kind = std::same_as<T, bool>            ? DataKind::boolean
                                  : std::same_as<T, std::int32_t>  ? DataKind::i32
                                  : std::same_as<T, std::uint32_t> ? DataKind::u32
                                                                   : DataKind::f32;
            return DataLayout{.kind = kind, .size = 4, .alignment = 4, .scalar_count = 1};
        }
    }
    static constexpr DataLayout value = make_layout();
    static_assert(value.size <= std::numeric_limits<std::uint32_t>::max(),
                  "Runes data layout exceeds the 32-bit byte-offset limit");
};
} // namespace detail

template <DataType T> [[nodiscard]] consteval const DataLayout &data_layout() {
    return detail::DataLayoutStorage<T>::value;
}

// Structural comparison also checks field names and array extents, so unrelated
// records with coincidentally equal sizes cannot satisfy a binding contract.
[[nodiscard]] constexpr std::strong_ordering compare_layout(const DataLayout &a, const DataLayout &b) {
    if (&a == &b) return std::strong_ordering::equal;
    const auto key = [](const DataLayout &v) {
        return std::tuple{v.kind,    v.size, v.alignment, v.scalar_count, v.lanes,
                          v.columns, v.name, v.extent,    v.fields.size()};
    };
    if (auto order = key(a) <=> key(b); order != 0) return order;
    if (a.kind == DataKind::array) return compare_layout(*a.element, *b.element);
    for (std::size_t i = 0; i < a.fields.size(); ++i) {
        if (auto order = a.fields[i].name <=> b.fields[i].name; order != 0) return order;
        if (auto order = a.fields[i].offset <=> b.fields[i].offset; order != 0) return order;
        if (auto order = compare_layout(*a.fields[i].type, *b.fields[i].type); order != 0) return order;
    }
    return std::strong_ordering::equal;
}
[[nodiscard]] constexpr bool same_layout(const DataLayout &a, const DataLayout &b) { return compare_layout(a, b) == 0; }

} // namespace runes

// C++20 recursive mapping keeps registration independent of a generated list
// of arities. Expansion supports at least 64 members, including on conforming
// MSVC (/Zc:preprocessor); no compiler-specific reflection is required.
#define RUNES_DETAIL_EXPAND_1(...) __VA_ARGS__
#define RUNES_DETAIL_EXPAND_2(...)                                                                                     \
    RUNES_DETAIL_EXPAND_1(RUNES_DETAIL_EXPAND_1(RUNES_DETAIL_EXPAND_1(RUNES_DETAIL_EXPAND_1(__VA_ARGS__))))
#define RUNES_DETAIL_EXPAND_3(...)                                                                                     \
    RUNES_DETAIL_EXPAND_2(RUNES_DETAIL_EXPAND_2(RUNES_DETAIL_EXPAND_2(RUNES_DETAIL_EXPAND_2(__VA_ARGS__))))
#define RUNES_DETAIL_EXPAND(...)                                                                                       \
    RUNES_DETAIL_EXPAND_3(RUNES_DETAIL_EXPAND_3(RUNES_DETAIL_EXPAND_3(RUNES_DETAIL_EXPAND_3(__VA_ARGS__))))
#define RUNES_DETAIL_PARENS ()
#define RUNES_DETAIL_MAP_AGAIN() RUNES_DETAIL_MAP_HELPER
#define RUNES_DETAIL_MAP_HELPER(macro, first, ...)                                                                     \
    macro(first) __VA_OPT__(RUNES_DETAIL_MAP_AGAIN RUNES_DETAIL_PARENS(macro, __VA_ARGS__))
#define RUNES_DETAIL_MAP(macro, ...) __VA_OPT__(RUNES_DETAIL_EXPAND(RUNES_DETAIL_MAP_HELPER(macro, __VA_ARGS__)))
#define RUNES_DETAIL_MEMBER(m) ::runes::StructMember{std::string_view{#m}, &this_type::m},
#define RUNES_DETAIL_HOST_OFFSET(m) offsetof(this_type, m),
#define RUNES_DETAIL_MEMBER_VIEW(m) Field<decltype(this_type::m)> m;
#define RUNES_DETAIL_MEMBER_INIT(m) , m(factory.template get<&this_type::m>())
#define RUNES_STRUCT(T, ...)                                                                                           \
    template <> struct runes::struct_traits<T> {                                                                       \
        using this_type = T;                                                                                           \
        static constexpr std::string_view name{#T};                                                                    \
        static constexpr auto members = std::tuple{RUNES_DETAIL_MAP(RUNES_DETAIL_MEMBER, __VA_ARGS__)};                \
        static constexpr auto host_offsets = std::array{RUNES_DETAIL_MAP(RUNES_DETAIL_HOST_OFFSET, __VA_ARGS__)};     \
        template <template <typename> typename Field> struct member_views : private std::tuple<> {                     \
            RUNES_DETAIL_MAP(RUNES_DETAIL_MEMBER_VIEW, __VA_ARGS__)                                                    \
            template <typename Factory> explicit member_views(Factory factory) : member_views(factory, 0) {}           \
                                                                                                                       \
          private:                                                                                                     \
            template <typename Factory> member_views(Factory &factory, int) : std::tuple<> {}                          \
            RUNES_DETAIL_MAP(RUNES_DETAIL_MEMBER_INIT, __VA_ARGS__) {}                                                 \
        };                                                                                                             \
    };                                                                                                                 \
    static_assert(::runes::DataType<T>, "RUNES_STRUCT requires nonempty plain data with supported fields")
