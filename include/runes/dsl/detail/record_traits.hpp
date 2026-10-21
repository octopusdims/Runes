#pragma once

#include <cstddef>
#include <array>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <runes/math/types.hpp>

namespace runes::dsl::detail {

// A registration describes local values, not a buffer's storage layout.
template <typename T> struct record_traits;

template <typename T>
concept RegisteredRecord = requires { record_traits<T>::members; };

template <typename T> struct member_type;
template <typename M, typename R> struct member_type<M R::*> { using type = M; };
template <typename R, std::size_t I>
using record_member_t = typename member_type<std::remove_cv_t<
    std::tuple_element_t<I, decltype(record_traits<R>::members)>>>::type;
template <typename R>
inline constexpr std::size_t record_size_v = std::tuple_size_v<decltype(record_traits<R>::members)>;

} // namespace runes::dsl::detail

namespace runes::dsl {
template <typename T>
concept DslRecord = detail::RegisteredRecord<std::remove_cv_t<T>>;
template <typename T>
concept DslData = DslPrimitive<T> || DslRecord<T>;
} // namespace runes::dsl
