#pragma once

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <runes/dsl/var.hpp>

namespace runes::dsl {

// Anonymous tuples use the same aggregate value and call ABI as named records.
template <DataType... Members> using Struct = Value<std::tuple<Members...>>;

namespace detail {

template <typename T, bool IsDsl = is_dsl_value_v<T>> struct struct_member_type {
    using raw = std::remove_cvref_t<T>;
    using type = std::conditional_t<std::same_as<raw, int>, std::int32_t, raw>;
};

template <typename T> struct struct_member_type<T, true> {
    using type = dsl_value_type_t<T>;
};

template <typename T> using struct_member_type_t = typename struct_member_type<T>::type;

} // namespace detail

template <typename... Values>
    requires((DataType<detail::struct_member_type_t<Values>>) && ...)
[[nodiscard]] auto make_struct(Values &&...values) {
    return Struct<detail::struct_member_type_t<Values>...>{
        detail::as_value<detail::struct_member_type_t<Values>>(std::forward<Values>(values))...};
}

} // namespace runes::dsl
