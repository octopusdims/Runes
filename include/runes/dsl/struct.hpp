#pragma once

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <runes/dsl/var.hpp>

namespace runes::dsl {

template<DslPrimitive... Members>
class Struct {
private:
    std::tuple<Expr<Members>...> _members;

public:
    explicit Struct(Expr<Members>... members)
        : _members{static_cast<Expr<Members>>(Var<Members>{members})...} {}

    template<std::size_t Index>
        requires(Index < sizeof...(Members))
    [[nodiscard]] const auto &get() const noexcept {
        return std::get<Index>(_members);
    }

    static constexpr std::size_t size = sizeof...(Members);
};

namespace detail {

template<typename T, bool IsDsl = is_dsl_value_v<T>>
struct struct_member_type {
    using raw = std::remove_cvref_t<T>;
    using type = std::conditional_t<std::same_as<raw, int>, std::int32_t, raw>;
};

template<typename T>
struct struct_member_type<T, true> { using type = dsl_value_type_t<T>; };

template<typename T>
using struct_member_type_t = typename struct_member_type<T>::type;

} // namespace detail

template<typename... Values>
    requires((DslPrimitive<detail::struct_member_type_t<Values>>) && ...)
[[nodiscard]] auto make_struct(Values &&...values) {
    return Struct<detail::struct_member_type_t<Values>...>{
        detail::as_expr<detail::struct_member_type_t<Values>>(
            std::forward<Values>(values))...};
}


} // namespace runes::dsl
