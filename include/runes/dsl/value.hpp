#pragma once
#include <source_location>
#include <type_traits>
#include <utility>
#include <runes/dsl/detail/function_builder.hpp>

namespace runes::dsl {
template <DataType T> class Value;
template <DataType T> class Var;
namespace detail {
template <DataType T>
[[nodiscard]] ir::NodeId value_literal_node(FunctionBuilder &b, const T &value, const SourceLocation &where) {
    if constexpr (AggregateType<T>) {
        auto result = b.literal(ir::type_of<T>(), {}, where);
        for_each_field(value, [&](std::size_t index, const auto &field) {
            result = b.insert_field(result, index, value_literal_node(b, field, where), where);
        });
        return result;
    } else if constexpr (is_float_matrix_v<T>) {
        constexpr auto n = is_float_matrix<T>::size;
        std::array<ir::NodeId, 4> columns{ir::invalid_node, ir::invalid_node, ir::invalid_node, ir::invalid_node};
        for (std::size_t i = 0; i < n; ++i) {
            columns[i] = b.literal(ir::type_of<FloatVec<n>>(), literal_words(value.columns[i]), where);
        }
        return b.construct(ir::type_of<T>(), columns, static_cast<std::uint8_t>(n), where);
    } else {
        return b.literal(ir::type_of<T>(), literal_words(value), where);
    }
}
template <DataType T> [[nodiscard]] Value<T> adopt_value(FunctionBuilder &, ir::NodeId);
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
    FunctionBuilder &builder;
    ir::NodeId node;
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
template <AggregateType T, typename... U> ir::NodeId aggregate_value_node(FunctionBuilder &, U &&...);
} // namespace detail
// Immutable device-value snapshot. Copy/move only copies the recording handle.
template <DataType T> class Value : public detail::named_fields<T, Value> {
    detail::FunctionBuilder *_builder{nullptr};
    ir::NodeId _node{ir::invalid_node};
    std::weak_ptr<const ir::Function> _context;
    Value(detail::FunctionBuilder &b, ir::NodeId node)
        : detail::named_fields<T, Value>{detail::value_fields<T>{b, node}}, _builder{&b}, _node{node},
          _context{b.function_ptr()} {}
    template <DataType U> friend Value<U> detail::adopt_value(detail::FunctionBuilder &, ir::NodeId);

  public:
    using value_type = T;
    Value() : Value{T{}} {}
    Value(const T &literal, const std::source_location &where = std::source_location::current())
        : Value{detail::FunctionBuilder::current(),
                detail::value_literal_node(detail::FunctionBuilder::current(), literal,
                                           SourceLocation::current(where))} {}
    Value(const Var<T> &position, const std::source_location &where = std::source_location::current())
        : Value{position.load(where)} {}
    template <typename... U>
        requires(detail::aggregate_initializable<T, U...>())
    Value(U &&...fields)
        : Value{detail::FunctionBuilder::current(),
                detail::aggregate_value_node<T>(detail::FunctionBuilder::current(), std::forward<U>(fields)...)} {}
    Value(const Value &) = default;
    Value(Value &&) noexcept = default;
    Value &operator=(const Value &) = delete;
    Value &operator=(Value &&) = delete;
    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        const auto context = _context.lock();
        if (!_builder || _node == ir::invalid_node || current != _builder || !context ||
            context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{
                Error{.code = ErrorCode::invalid_program,
                      .message = "value is invalid or belongs to a different recording context"}};
        }
        return *_builder;
    }
    [[nodiscard]] ir::NodeId node() const {
        (void)builder();
        return _node;
    }
    template <std::size_t I>
        requires(AggregateType<T> && I < data_layout<T>().member_count())
    [[nodiscard]] auto get() const {
        auto &b = builder();
        return detail::adopt_value<detail::aggregate_element_t<T, I>>(b, b.field(_node, I));
    }
    [[nodiscard]] auto operator[](std::size_t index) const
        requires(runes::detail::fixed_array<T>::value)
    {
        using Element = typename runes::detail::fixed_array<T>::element_type;
        auto &b = builder();
        return detail::adopt_value<Element>(b, b.field(_node, index));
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
template <DataType T> [[nodiscard]] Value<T> adopt_value(FunctionBuilder &b, ir::NodeId node) {
    return Value<T>{b, node};
}
template <DataType T> struct is_value<Value<T>> : std::true_type {};
template <DataType T> struct dsl_value_type<Value<T>> {
    using type = T;
};
template <DataType T>
[[nodiscard]] Value<T> literal_value(const T &v, SourceLocation location = SourceLocation::current()) {
    auto &b = FunctionBuilder::current();
    return adopt_value<T>(b, value_literal_node(b, v, location));
}
template <DataType T>
[[nodiscard]] Value<T> materialize(FunctionBuilder &b, ir::NodeId node, SourceLocation location = {}) {
    // Immutable snapshot anchor: this local is never exposed as a Var.
    return adopt_value<T>(b, b.definition(ir::type_of<T>(), node, std::move(location)));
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
template <AggregateType T, typename... U> ir::NodeId aggregate_value_node(FunctionBuilder &b, U &&...fields) {
    auto result = b.literal(ir::type_of<T>(), {}, {});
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
