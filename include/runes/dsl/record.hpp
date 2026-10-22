#pragma once

#include <runes/dsl/var.hpp>
#include <runes/dsl/detail/record_traits.hpp>

namespace runes::dsl::detail {
template <typename R, template <typename> typename Field>
using record_fields_t = typename record_traits<R>::template runes_record_fields<Field>;

template <typename R, template <typename> typename Field, typename Tuple, std::size_t... I>
record_fields_t<R, Field> record_from_tuple(Tuple &&values, std::index_sequence<I...>) {
    if constexpr (std::tuple_size_v<std::remove_cvref_t<Tuple>> == record_size_v<R>) {
        return {Field<record_member_t<R, I>>{std::get<I>(std::forward<Tuple>(values))}...};
    } else {
        const R defaults{};
        return {([&] {
            if constexpr (I < std::tuple_size_v<std::remove_cvref_t<Tuple>>)
                return Field<record_member_t<R, I>>{std::get<I>(std::forward<Tuple>(values))};
            else
                return Field<record_member_t<R, I>>{defaults.*std::get<I>(record_traits<R>::members)};
        }())...};
    }
}
template <typename R, std::size_t... I>
record_fields_t<R, Value> record_from_host(const R &value, std::index_sequence<I...>) {
    return {Value<record_member_t<R, I>>{value.*std::get<I>(record_traits<R>::members)}...};
}
template <typename R, std::size_t... I>
void store_record(Var<R> &target, const Value<R> &value, const std::source_location &where,
                   std::index_sequence<I...>) {
    const auto input = value.fields_tuple();
    const auto output = target.fields_tuple();
    (std::get<I>(output).store(std::get<I>(input), where), ...);
}
template <typename R> consteval bool record_names_valid() {
    for (const auto name : record_traits<R>::names)
        if (name == "load" || name == "store" || name == "fields_tuple" || name == "value_type" ||
            name == "Value" || name == "Var" || name.starts_with("runes_record_")) return false;
    return true;
}
} // namespace runes::dsl::detail

namespace runes::dsl {
template <DslRecord R> class Value<R> : public detail::record_fields_t<R, Value> {
  public:
    static_assert(detail::record_size_v<R> > 0, "Runes records require at least one member");
    static_assert(detail::record_names_valid<R>(), "record field name conflicts with the Value/Var interface");
    using value_type = R;
    Value() : Value{R{}} {}
    Value(const R &value)
        : detail::record_fields_t<R, Value>{detail::record_from_host(value,
              std::make_index_sequence<detail::record_size_v<R>>{})} {}
    template <typename... Members>
        requires(sizeof...(Members) > 0 && sizeof...(Members) <= detail::record_size_v<R> &&
                 (sizeof...(Members) == detail::record_size_v<R> || std::default_initializable<R>) &&
                 !(sizeof...(Members) == 1 && ((std::same_as<std::remove_cvref_t<Members>, R> ||
                                                std::same_as<std::remove_cvref_t<Members>, Value>) || ...)))
    Value(Members &&...members)
        : detail::record_fields_t<R, Value>{detail::record_from_tuple<R, Value>(
              std::forward_as_tuple(std::forward<Members>(members)...),
              std::make_index_sequence<detail::record_size_v<R>>{})} {}
    Value(const Value &) = default;
    Value(Value &&) noexcept = default;
    Value &operator=(const Value &) = delete;
    Value &operator=(Value &&) = delete;
    [[nodiscard]] auto fields_tuple() const noexcept { return detail::record_traits<R>::tie(*this); }
};

template <DslRecord R> class Var<R> : public detail::record_fields_t<R, Var> {
  public:
    static_assert(detail::record_names_valid<R>(), "record field name conflicts with the Value/Var interface");
    using value_type = R;
    Var() : Var{Value<R>{}} {}
    Var(const Value<R> &value)
        : detail::record_fields_t<R, Var>{detail::record_from_tuple<R, Var>(value.fields_tuple(),
              std::make_index_sequence<detail::record_size_v<R>>{})} {}
    Var(const R &value) : Var{Value<R>{value}} {}
    template <typename... Members>
        requires(sizeof...(Members) > 0 && sizeof...(Members) <= detail::record_size_v<R> &&
                 (sizeof...(Members) == detail::record_size_v<R> || std::default_initializable<R>) &&
                 !(sizeof...(Members) == 1 && ((std::same_as<std::remove_cvref_t<Members>, R> ||
                                                std::same_as<std::remove_cvref_t<Members>, Value<R>> ||
                                                std::same_as<std::remove_cvref_t<Members>, Var>) || ...)))
    Var(Members &&...members) : Var{Value<R>{std::forward<Members>(members)...}} {}
    Var(const Var &) = delete;
    Var &operator=(const Var &) = delete;
    Var(Var &&) noexcept = default;
    Var &operator=(Var &&) = delete;
    [[nodiscard]] auto fields_tuple() noexcept { return detail::record_traits<R>::tie(*this); }
    [[nodiscard]] auto fields_tuple() const noexcept { return detail::record_traits<R>::tie(*this); }
    [[nodiscard]] Value<R> load(const std::source_location &where = std::source_location::current()) const {
        return std::apply([&](const auto &...field) { return Value<R>{field.load(where)...}; }, fields_tuple());
    }
    void store(const Value<R> &value, const std::source_location &where = std::source_location::current()) {
        // Value leaves are already snapshots. A position source is completely
        // loaded before the first field is written, including nested records.
        detail::store_record(*this, value, where, std::make_index_sequence<detail::record_size_v<R>>{});
    }
    void store(const Var &value, const std::source_location &where = std::source_location::current()) {
        const auto snapshot = value.load(where);
        store(snapshot, where);
    }
    void store(const R &value, const std::source_location &where = std::source_location::current()) {
        store(Value<R>{value}, where);
    }
};
namespace detail {
template <DslRecord R> struct is_value<Value<R>> : std::true_type {};
template <DslRecord R> struct is_var<Var<R>> : std::true_type {};
template <DslRecord R> struct dsl_value_type<Value<R>> { using type = R; };
template <DslRecord R> struct dsl_value_type<Var<R>> { using type = R; };
template <DslRecord R> [[nodiscard]] Value<R> as_value(const Value<R> &value) { return value; }
template <DslRecord R> [[nodiscard]] Value<R> as_value(const R &value) { return Value<R>{value}; }
} // namespace detail

template <DslRecord R>
[[nodiscard]] Value<R> load(const Var<R> &value, const std::source_location &where = std::source_location::current()) {
    return value.load(where);
}
template <DslRecord R, typename V>
void store(Var<R> &target, V &&value, const std::source_location &where = std::source_location::current()) {
    target.store(std::forward<V>(value), where);
}
} // namespace runes::dsl

// Invoke at namespace scope outside other namespaces, using a qualified type
// name when necessary. Each host member is listed once at the call site.

#define RUNES_DETAIL_RECORD_FIELD(T, M) runes_record_field_t<decltype(T::M)> M;
#define RUNES_DETAIL_RECORD_POINTER(T, M) &T::M
#define RUNES_DETAIL_RECORD_ACCESS(T, M) value.M
#define RUNES_DETAIL_RECORD_NAME(T, M) std::string_view{#M}
#define RUNES_DETAIL_RECORD_JOIN_(A, B) A##B
#define RUNES_DETAIL_RECORD_JOIN(A, B) RUNES_DETAIL_RECORD_JOIN_(A, B)
#define RUNES_DETAIL_RECORD_FIELDS_1(F, T, A1) F(T, A1)
#define RUNES_DETAIL_RECORD_VALUES_1(F, T, A1) F(T, A1)
#define RUNES_DETAIL_RECORD_FIELDS_2(F, T, A1, A2) F(T, A1) F(T, A2)
#define RUNES_DETAIL_RECORD_VALUES_2(F, T, A1, A2) F(T, A1), F(T, A2)
#define RUNES_DETAIL_RECORD_FIELDS_3(F, T, A1, A2, A3) F(T, A1) F(T, A2) F(T, A3)
#define RUNES_DETAIL_RECORD_VALUES_3(F, T, A1, A2, A3) F(T, A1), F(T, A2), F(T, A3)
#define RUNES_DETAIL_RECORD_FIELDS_4(F, T, A1, A2, A3, A4) F(T, A1) F(T, A2) F(T, A3) F(T, A4)
#define RUNES_DETAIL_RECORD_VALUES_4(F, T, A1, A2, A3, A4) F(T, A1), F(T, A2), F(T, A3), F(T, A4)
#define RUNES_DETAIL_RECORD_FIELDS_5(F, T, A1, A2, A3, A4, A5) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5)
#define RUNES_DETAIL_RECORD_VALUES_5(F, T, A1, A2, A3, A4, A5) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5)
#define RUNES_DETAIL_RECORD_FIELDS_6(F, T, A1, A2, A3, A4, A5, A6) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6)
#define RUNES_DETAIL_RECORD_VALUES_6(F, T, A1, A2, A3, A4, A5, A6) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6)
#define RUNES_DETAIL_RECORD_FIELDS_7(F, T, A1, A2, A3, A4, A5, A6, A7) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7)
#define RUNES_DETAIL_RECORD_VALUES_7(F, T, A1, A2, A3, A4, A5, A6, A7) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7)
#define RUNES_DETAIL_RECORD_FIELDS_8(F, T, A1, A2, A3, A4, A5, A6, A7, A8) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8)
#define RUNES_DETAIL_RECORD_VALUES_8(F, T, A1, A2, A3, A4, A5, A6, A7, A8) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8)
#define RUNES_DETAIL_RECORD_FIELDS_9(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9)
#define RUNES_DETAIL_RECORD_VALUES_9(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9)
#define RUNES_DETAIL_RECORD_FIELDS_10(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10)
#define RUNES_DETAIL_RECORD_VALUES_10(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10)
#define RUNES_DETAIL_RECORD_FIELDS_11(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11)
#define RUNES_DETAIL_RECORD_VALUES_11(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11)
#define RUNES_DETAIL_RECORD_FIELDS_12(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12)
#define RUNES_DETAIL_RECORD_VALUES_12(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12)
#define RUNES_DETAIL_RECORD_FIELDS_13(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13)
#define RUNES_DETAIL_RECORD_VALUES_13(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13)
#define RUNES_DETAIL_RECORD_FIELDS_14(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14)
#define RUNES_DETAIL_RECORD_VALUES_14(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14)
#define RUNES_DETAIL_RECORD_FIELDS_15(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15)
#define RUNES_DETAIL_RECORD_VALUES_15(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15)
#define RUNES_DETAIL_RECORD_FIELDS_16(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16)
#define RUNES_DETAIL_RECORD_VALUES_16(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16)
#define RUNES_DETAIL_RECORD_FIELDS_17(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17)
#define RUNES_DETAIL_RECORD_VALUES_17(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17)
#define RUNES_DETAIL_RECORD_FIELDS_18(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18)
#define RUNES_DETAIL_RECORD_VALUES_18(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18)
#define RUNES_DETAIL_RECORD_FIELDS_19(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19)
#define RUNES_DETAIL_RECORD_VALUES_19(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19)
#define RUNES_DETAIL_RECORD_FIELDS_20(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20)
#define RUNES_DETAIL_RECORD_VALUES_20(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20)
#define RUNES_DETAIL_RECORD_FIELDS_21(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21)
#define RUNES_DETAIL_RECORD_VALUES_21(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21)
#define RUNES_DETAIL_RECORD_FIELDS_22(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21) F(T, A22)
#define RUNES_DETAIL_RECORD_VALUES_22(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21), F(T, A22)
#define RUNES_DETAIL_RECORD_FIELDS_23(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21) F(T, A22) F(T, A23)
#define RUNES_DETAIL_RECORD_VALUES_23(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21), F(T, A22), F(T, A23)
#define RUNES_DETAIL_RECORD_FIELDS_24(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21) F(T, A22) F(T, A23) F(T, A24)
#define RUNES_DETAIL_RECORD_VALUES_24(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21), F(T, A22), F(T, A23), F(T, A24)
#define RUNES_DETAIL_RECORD_FIELDS_25(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21) F(T, A22) F(T, A23) F(T, A24) F(T, A25)
#define RUNES_DETAIL_RECORD_VALUES_25(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21), F(T, A22), F(T, A23), F(T, A24), F(T, A25)
#define RUNES_DETAIL_RECORD_FIELDS_26(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21) F(T, A22) F(T, A23) F(T, A24) F(T, A25) F(T, A26)
#define RUNES_DETAIL_RECORD_VALUES_26(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21), F(T, A22), F(T, A23), F(T, A24), F(T, A25), F(T, A26)
#define RUNES_DETAIL_RECORD_FIELDS_27(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21) F(T, A22) F(T, A23) F(T, A24) F(T, A25) F(T, A26) F(T, A27)
#define RUNES_DETAIL_RECORD_VALUES_27(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21), F(T, A22), F(T, A23), F(T, A24), F(T, A25), F(T, A26), F(T, A27)
#define RUNES_DETAIL_RECORD_FIELDS_28(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21) F(T, A22) F(T, A23) F(T, A24) F(T, A25) F(T, A26) F(T, A27) F(T, A28)
#define RUNES_DETAIL_RECORD_VALUES_28(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21), F(T, A22), F(T, A23), F(T, A24), F(T, A25), F(T, A26), F(T, A27), F(T, A28)
#define RUNES_DETAIL_RECORD_FIELDS_29(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28, A29) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21) F(T, A22) F(T, A23) F(T, A24) F(T, A25) F(T, A26) F(T, A27) F(T, A28) F(T, A29)
#define RUNES_DETAIL_RECORD_VALUES_29(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28, A29) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21), F(T, A22), F(T, A23), F(T, A24), F(T, A25), F(T, A26), F(T, A27), F(T, A28), F(T, A29)
#define RUNES_DETAIL_RECORD_FIELDS_30(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28, A29, A30) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21) F(T, A22) F(T, A23) F(T, A24) F(T, A25) F(T, A26) F(T, A27) F(T, A28) F(T, A29) F(T, A30)
#define RUNES_DETAIL_RECORD_VALUES_30(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28, A29, A30) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21), F(T, A22), F(T, A23), F(T, A24), F(T, A25), F(T, A26), F(T, A27), F(T, A28), F(T, A29), F(T, A30)
#define RUNES_DETAIL_RECORD_FIELDS_31(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28, A29, A30, A31) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21) F(T, A22) F(T, A23) F(T, A24) F(T, A25) F(T, A26) F(T, A27) F(T, A28) F(T, A29) F(T, A30) F(T, A31)
#define RUNES_DETAIL_RECORD_VALUES_31(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28, A29, A30, A31) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21), F(T, A22), F(T, A23), F(T, A24), F(T, A25), F(T, A26), F(T, A27), F(T, A28), F(T, A29), F(T, A30), F(T, A31)
#define RUNES_DETAIL_RECORD_FIELDS_32(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28, A29, A30, A31, A32) F(T, A1) F(T, A2) F(T, A3) F(T, A4) F(T, A5) F(T, A6) F(T, A7) F(T, A8) F(T, A9) F(T, A10) F(T, A11) F(T, A12) F(T, A13) F(T, A14) F(T, A15) F(T, A16) F(T, A17) F(T, A18) F(T, A19) F(T, A20) F(T, A21) F(T, A22) F(T, A23) F(T, A24) F(T, A25) F(T, A26) F(T, A27) F(T, A28) F(T, A29) F(T, A30) F(T, A31) F(T, A32)
#define RUNES_DETAIL_RECORD_VALUES_32(F, T, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28, A29, A30, A31, A32) F(T, A1), F(T, A2), F(T, A3), F(T, A4), F(T, A5), F(T, A6), F(T, A7), F(T, A8), F(T, A9), F(T, A10), F(T, A11), F(T, A12), F(T, A13), F(T, A14), F(T, A15), F(T, A16), F(T, A17), F(T, A18), F(T, A19), F(T, A20), F(T, A21), F(T, A22), F(T, A23), F(T, A24), F(T, A25), F(T, A26), F(T, A27), F(T, A28), F(T, A29), F(T, A30), F(T, A31), F(T, A32)
#define RUNES_DETAIL_RECORD_COUNT_(A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, A17, A18, A19, A20, A21, A22, A23, A24, A25, A26, A27, A28, A29, A30, A31, A32, N, ...) N
#define RUNES_DETAIL_RECORD_EXPAND(...) __VA_ARGS__
#define RUNES_DETAIL_RECORD_COUNT(...) RUNES_DETAIL_RECORD_EXPAND(RUNES_DETAIL_RECORD_COUNT_(__VA_ARGS__, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1))
#define RUNES_DETAIL_RECORD_FIELDS(F, T, ...) \
    RUNES_DETAIL_RECORD_EXPAND(RUNES_DETAIL_RECORD_JOIN(RUNES_DETAIL_RECORD_FIELDS_, RUNES_DETAIL_RECORD_COUNT(__VA_ARGS__))(F, T, __VA_ARGS__))
#define RUNES_DETAIL_RECORD_VALUES(F, T, ...) \
    RUNES_DETAIL_RECORD_EXPAND(RUNES_DETAIL_RECORD_JOIN(RUNES_DETAIL_RECORD_VALUES_, RUNES_DETAIL_RECORD_COUNT(__VA_ARGS__))(F, T, __VA_ARGS__))
#define RUNES_RECORD(T, ...) \
    template <> struct runes::dsl::detail::record_traits<T> { \
        static constexpr auto members = std::tuple{RUNES_DETAIL_RECORD_VALUES(RUNES_DETAIL_RECORD_POINTER, T, __VA_ARGS__)}; \
        static constexpr auto names = std::array{RUNES_DETAIL_RECORD_VALUES(RUNES_DETAIL_RECORD_NAME, T, __VA_ARGS__)}; \
        template <template <typename> typename runes_record_field_t> struct runes_record_fields { RUNES_DETAIL_RECORD_FIELDS(RUNES_DETAIL_RECORD_FIELD, T, __VA_ARGS__) }; \
        template <typename Self> static auto tie(Self &value) noexcept { \
            return std::tie(RUNES_DETAIL_RECORD_VALUES(RUNES_DETAIL_RECORD_ACCESS, T, __VA_ARGS__)); \
        } \
    }
