#pragma once

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <runes/dsl/record.hpp>

namespace runes::dsl {

template<DslData... Members>
class Struct {
private:
    std::tuple<Value<Members>...> _members;

public:
    explicit Struct(Value<Members>... members)
        : _members{members...} {}

    template<std::size_t Index>
        requires(Index < sizeof...(Members))
    [[nodiscard]] const auto &get() const noexcept {
        return std::get<Index>(_members);
    }

    [[nodiscard]] const auto &fields_tuple() const noexcept { return _members; }

    static constexpr std::size_t size = sizeof...(Members);
};

namespace detail {

template<typename T, bool IsDsl = is_value_v<T>>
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
    requires((DslData<detail::struct_member_type_t<Values>>) && ...)
[[nodiscard]] auto make_struct(Values &&...values) {
    return Struct<detail::struct_member_type_t<Values>...>{
        detail::as_value<detail::struct_member_type_t<Values>>(
            std::forward<Values>(values))...};
}


} // namespace runes::dsl
