#pragma once
#include <source_location>
#include <type_traits>
#include <utility>
#include <runes/dsl/recorder.hpp>

namespace runes::dsl {
template <DataType T> class Value;
template <DataType T> class Var;
namespace detail {
template <DataType T>
[[nodiscard]] ast::ExprId value_literal_node(Recorder &b, const T &value, const SourceLocation &where) {
    if constexpr (AggregateType<T>) {
        auto result = b.literal(runes::type_of<T>(), {}, where);
        for_each_field(value, [&](std::size_t index, const auto &field) {
            result = b.insert_field(result, index, value_literal_node(b, field, where), where);
        });
        return result;
    } else if constexpr (is_float_matrix_v<T>) {
        constexpr auto n = is_float_matrix<T>::size;
        std::array<ast::ExprId, 4> columns{ast::invalid_expr, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr};
        for (std::size_t i = 0; i < n; ++i) {
            columns[i] = b.literal(runes::type_of<FloatVec<n>>(), literal_words(value.columns[i]), where);
        }
        return b.construct(runes::type_of<T>(), columns, static_cast<std::uint8_t>(n), where);
    } else {
        return b.literal(runes::type_of<T>(), literal_words(value), where);
    }
}
template <DataType T>
[[nodiscard]] ast::ExprId value_literal_node(Recorder &b, const T &value, SourceLocation &&where) {
    if constexpr (AggregateType<T> || is_float_matrix_v<T>)
        return value_literal_node(b, value, static_cast<const SourceLocation &>(where));
    else
        return b.literal(runes::type_of<T>(), literal_words(value), std::move(where));
}
template <DataType T> [[nodiscard]] Value<T> adopt_value(Recorder &, ast::ExprId);

// A component is itself a scalar Value. It can outlive its parent temporary,
// participate in template argument deduction and cross no recording boundaries.
template <DataType T> struct ValueStorage {
  protected:
    NodeRef _runes_ref;
    explicit ValueStorage(Recorder &builder, ast::ExprId node, unsigned lane) : _runes_ref{builder.id(), node, lane} {}
};

template <typename S> struct ValueStorage<Vec<S, 2>> {
  protected:
    NodeRef _runes_ref;
    explicit ValueStorage(Recorder &owner, ast::ExprId node, unsigned)
        : _runes_ref{owner.id(), node}, x{owner,node,0}, y{owner,node,1}, r{x}, g{y} {}
  public:
    Value<S> x, y, r, g;
};

template <typename S> struct ValueStorage<Vec<S, 3>> : ValueStorage<Vec<S, 2>> {
  protected:
    explicit ValueStorage(Recorder &owner, ast::ExprId node, unsigned lane)
        : ValueStorage<Vec<S, 2>>{owner,node,lane}, z{owner,node,2}, b{z} {}
  public:
    Value<S> z, b;
};

template <typename S> struct ValueStorage<Vec<S, 4>> : ValueStorage<Vec<S, 3>> {
  protected:
    explicit ValueStorage(Recorder &owner, ast::ExprId node, unsigned lane)
        : ValueStorage<Vec<S, 3>>{owner,node,lane}, w{owner,node,3}, a{w} {}
  public:
    Value<S> w, a;
};

template <typename T, bool = runes::detail::tuple_data<T>::value> struct tuple_extent {};
template <typename T> struct tuple_extent<T, true> {
    static constexpr std::size_t size = std::tuple_size_v<T>;
};
template <DataType T, template <DataType> typename Handle, bool = RegisteredStruct<T>>
struct named_fields : tuple_extent<T> {
    template <typename Factory> explicit named_fields(Factory) {}
};
template <DataType T, template <DataType> typename Handle>
struct named_fields<T, Handle, true> : struct_traits<T>::template member_views<Handle> {
    template <typename Factory>
    explicit named_fields(Factory factory) : struct_traits<T>::template member_views<Handle>{factory} {}
};
template <DataType T> struct value_fields {
    Recorder &builder;
    ast::ExprId node;
    template <auto Member> auto get() const {
        using Field = std::remove_cvref_t<decltype(std::declval<T>().*Member)>;
        return adopt_value<Field>(builder, builder.field(node, member_index<T, Member>()));
    }
};
template <typename T, typename U>
concept HostValueFor =
    DataType<T> && !is_dsl_value_v<U> && (std::convertible_to<U, T> || std::same_as<std::remove_cvref_t<U>, T>);

template <AggregateType T, std::size_t I>
using aggregate_element_t = std::remove_cvref_t<decltype([] {
    if constexpr (RegisteredStruct<T>)
        return std::type_identity<typename std::tuple_element_t<I, decltype(struct_traits<T>::members)>::value_type>{};
    else if constexpr (runes::detail::tuple_data<T>::value)
        return std::type_identity<std::tuple_element_t<I, T>>{};
    else
        return std::type_identity<typename runes::detail::fixed_array<T>::element_type>{};
}())>::type;
template <typename T, typename U> consteval bool field_initializable() {
    if constexpr (is_dsl_value_v<U>)
        return std::same_as<T, dsl_value_type_t<U>>;
    else
        return HostValueFor<T, U>;
}
template <typename T, typename... U> consteval bool aggregate_initializable() {
    if constexpr (!AggregateType<T>)
        return false;
    else if constexpr (sizeof...(U) > data_layout<T>().member_count() ||
                       (!RegisteredStruct<T> && sizeof...(U) != data_layout<T>().member_count()))
        return false;
    else
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return (field_initializable<aggregate_element_t<T, I>, U>() && ...);
        }(std::index_sequence_for<U...>{});
}
template <AggregateType T, typename... U> ast::ExprId aggregate_value_node(Recorder &, U &&...);
} // namespace detail
// Immutable device-value snapshot. Copy/move only copies the recording handle.
template <DataType T> class Value : public detail::named_fields<T, Value>, public detail::ValueStorage<T> {
    template <DataType U> friend struct detail::ValueStorage;
    Value(detail::Recorder &b, ast::ExprId node, unsigned lane = 4)
        : detail::named_fields<T, Value>{detail::value_fields<T>{b, node}},
          detail::ValueStorage<T>{b, node, lane} {}
    template <DataType U> friend Value<U> detail::adopt_value(detail::Recorder &, ast::ExprId);

  public:
    using value_type = T;
    Value() : Value{T{}} {}
    Value(const T &literal, const std::source_location &where = std::source_location::current())
        : Value{detail::Recorder::current(),
                detail::value_literal_node(detail::Recorder::current(), literal, SourceLocation::current(where))} {}
    Value(const Var<T> &position, const std::source_location &where = std::source_location::current())
        : Value{position.load(where)} {}
    template <typename... U>
        requires(detail::aggregate_initializable<T, U...>())
    Value(U &&...fields)
        : Value{detail::Recorder::current(),
                detail::aggregate_value_node<T>(detail::Recorder::current(), std::forward<U>(fields)...)} {}
    Value(const Value &) = default;
    Value(Value &&) noexcept = default;
    Value &operator=(const Value &) = delete;
    Value &operator=(Value &&) = delete;
    [[nodiscard]] detail::Recorder &builder() const {
        return detail::require_recorder(this->_runes_ref,
                                        "value is invalid or belongs to a different recording context");
    }
    [[nodiscard]] ast::ExprId node() const {
        auto &owner = builder();
        const auto ref = this->_runes_ref;
        if constexpr (DslPrimitive<T> && !is_vec_v<T> && !is_float_matrix_v<T>) {
            if (ref.lane < 4) return owner.component(ref.node, ref.lane, type_of<T>());
        }
        return ref.node;
    }
    template <std::size_t I>
        requires(AggregateType<T> && I < data_layout<T>().member_count())
    [[nodiscard]] auto get() const {
        auto &b = builder();
        return detail::adopt_value<detail::aggregate_element_t<T, I>>(b, b.field(this->_runes_ref.node, I));
    }
    template <std::size_t I>
        requires(is_vec_v<T> && I < is_vec<T>::size)
    [[nodiscard]] auto get(const std::source_location &where = std::source_location::current()) const {
        using S = typename is_vec<T>::scalar_type;
        auto &b = builder();
        return detail::adopt_value<S>(
            b, b.component(this->_runes_ref.node, static_cast<std::uint32_t>(I), runes::type_of<S>(),
                         SourceLocation::current(where)));
    }
    template <std::size_t... I>
        requires(is_vec_v<T> && sizeof...(I) >= 2u && sizeof...(I) <= 4u && ((I < is_vec<T>::size) && ...))
    [[nodiscard]] auto swizzle(const std::source_location &where = std::source_location::current()) const {
        using S = typename is_vec<T>::scalar_type;
        auto &b = builder();
        const auto location = SourceLocation::current(where);
        std::array<ast::ExprId, 4> nodes{ast::invalid_expr, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr};
        std::size_t k = 0;
        ((nodes[k++] = b.component(this->_runes_ref.node, static_cast<std::uint32_t>(I), runes::type_of<S>(),
                                 location)),
         ...);
        return detail::adopt_value<Vec<S, sizeof...(I)>>(
            b,
            b.definition(runes::type_of<Vec<S, sizeof...(I)>>(),
                         b.construct(runes::type_of<Vec<S, sizeof...(I)>>(), nodes,
                                     static_cast<std::uint32_t>(sizeof...(I)), location),
                         location));
    }
    [[nodiscard]] auto xx(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T>) { return swizzle<0, 0>(where); }
    [[nodiscard]] auto xy(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T>) { return swizzle<0, 1>(where); }
    [[nodiscard]] auto yx(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T>) { return swizzle<1, 0>(where); }
    [[nodiscard]] auto yy(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T>) { return swizzle<1, 1>(where); }
    [[nodiscard]] auto rg(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T>) { return swizzle<0, 1>(where); }
    [[nodiscard]] auto xz(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<0, 2>(where); }
    [[nodiscard]] auto yz(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<1, 2>(where); }
    [[nodiscard]] auto zx(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<2, 0>(where); }
    [[nodiscard]] auto zy(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<2, 1>(where); }
    [[nodiscard]] auto zz(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<2, 2>(where); }
    [[nodiscard]] auto rb(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<0, 2>(where); }
    [[nodiscard]] auto gb(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<1, 2>(where); }
    [[nodiscard]] auto xyz(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<0, 1, 2>(where); }
    [[nodiscard]] auto xzy(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<0, 2, 1>(where); }
    [[nodiscard]] auto yxz(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<1, 0, 2>(where); }
    [[nodiscard]] auto yzx(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<1, 2, 0>(where); }
    [[nodiscard]] auto zxy(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<2, 0, 1>(where); }
    [[nodiscard]] auto zyx(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<2, 1, 0>(where); }
    [[nodiscard]] auto rgb(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 3u) { return swizzle<0, 1, 2>(where); }
    [[nodiscard]] auto xw(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<0, 3>(where); }
    [[nodiscard]] auto yw(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<1, 3>(where); }
    [[nodiscard]] auto zw(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<2, 3>(where); }
    [[nodiscard]] auto wx(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<3, 0>(where); }
    [[nodiscard]] auto wy(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<3, 1>(where); }
    [[nodiscard]] auto wz(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<3, 2>(where); }
    [[nodiscard]] auto ww(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<3, 3>(where); }
    [[nodiscard]] auto xyw(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<0, 1, 3>(where); }
    [[nodiscard]] auto xzw(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<0, 2, 3>(where); }
    [[nodiscard]] auto yzw(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<1, 2, 3>(where); }
    [[nodiscard]] auto xyzw(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<0, 1, 2, 3>(where); }
    [[nodiscard]] auto rgba(const std::source_location &where = std::source_location::current()) const requires(is_vec_v<T> && is_vec<T>::size >= 4u) { return swizzle<0, 1, 2, 3>(where); }
    [[nodiscard]] auto operator[](std::size_t index) const
        requires(runes::detail::fixed_array<T>::value)
    {
        using Element = typename runes::detail::fixed_array<T>::element_type;
        auto &b = builder();
        return detail::adopt_value<Element>(b, b.field(this->_runes_ref.node, index));
    }
};

template <DataType T> Value(const Var<T> &) -> Value<T>;
// Member pointers provide an unambiguous spelling when a field shares a name
// with a handle operation (for example node, builder, or get).
template <auto Member, RegisteredStruct T> [[nodiscard]] auto field(const Value<T> &value) {
    using Field = std::remove_cvref_t<decltype(std::declval<T>().*Member)>;
    auto &builder = value.builder();
    return detail::adopt_value<Field>(builder, builder.field(value.node(), member_index<T, Member>()));
}

namespace detail {
template <DataType T> [[nodiscard]] Value<T> adopt_value(Recorder &b, ast::ExprId node) { return Value<T>{b, node}; }
template <DataType T> struct is_value<Value<T>> : std::true_type {};
template <DataType T> struct dsl_value_type<Value<T>> {
    using type = T;
};
template <DataType T>
[[nodiscard]] Value<T> literal_value(const T &v, SourceLocation location = SourceLocation::current()) {
    auto &b = Recorder::current();
    return adopt_value<T>(b, value_literal_node(b, v, std::move(location)));
}
template <DataType T> [[nodiscard]] Value<T> materialize(Recorder &b, ast::ExprId node, SourceLocation location = {}) {
    // Immutable snapshot anchor: this local is never exposed as a Var.
    return adopt_value<T>(b, b.definition(runes::type_of<T>(), node, std::move(location)));
}
template <DataType T> [[nodiscard]] Value<T> as_value(const Value<T> &v) { return v; }
template <DataType T> [[nodiscard]] Value<T> as_value(const Var<T> &v) { return v.load(); }
template <DataType T, typename U>
    requires HostValueFor<T, U>
[[nodiscard]] Value<T> as_value(U &&v) {
    if constexpr (std::same_as<std::remove_cvref_t<U>, T>)
        return literal_value<T>(v);
    else
        return literal_value<T>(static_cast<T>(std::forward<U>(v)));
}
template <AggregateType T, typename... U> ast::ExprId aggregate_value_node(Recorder &b, U &&...fields) {
    auto result = b.literal(runes::type_of<T>(), {}, {});
    auto tuple = std::forward_as_tuple(std::forward<U>(fields)...);
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        ((result = b.insert_field(result, I, as_value<aggregate_element_t<T, I>>(std::get<I>(tuple)).node())), ...);
    }(std::index_sequence_for<U...>{});
    if constexpr (sizeof...(U) < data_layout<T>().member_count()) {
        // Omitted members retain the registered C++ record's default values.
        for_each_field(T{}, [&](std::size_t index, const auto &field) {
            if (index >= sizeof...(U)) result = b.insert_field(result, index, value_literal_node(b, field, {}));
        });
    }
    return result;
}
} // namespace detail
} // namespace runes::dsl
