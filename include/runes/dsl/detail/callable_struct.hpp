#pragma once

#include <type_traits>
#include <utility>
#include <vector>
#include <runes/dsl/struct.hpp>

namespace runes::dsl::detail {

template <typename T>
concept PrimitiveSnapshot = is_value_v<T> && DslPrimitive<dsl_value_type_t<T>>;

template <typename T> consteval std::size_t aggregate_leaf_count() {
    if constexpr (PrimitiveSnapshot<T>) return 1;
    else {
        using Tuple = std::remove_cvref_t<decltype(std::declval<const T &>().fields_tuple())>;
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return (std::size_t{0} + ... + aggregate_leaf_count<std::remove_cvref_t<std::tuple_element_t<I, Tuple>>>());
        }(std::make_index_sequence<std::tuple_size_v<Tuple>>{});
    }
}

// Records and anonymous Structs use the same recursive layout. These routines
// only enumerate handles; they never materialize a value or invent storage ABI.
template <typename T> void append_aggregate_types(std::vector<ir::Type> &result) {
    if constexpr (PrimitiveSnapshot<T>) {
        result.push_back(ir::type_of<dsl_value_type_t<T>>());
    } else {
        using Tuple = std::remove_cvref_t<decltype(std::declval<const T &>().fields_tuple())>;
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (append_aggregate_types<std::remove_cvref_t<std::tuple_element_t<I, Tuple>>>(result), ...);
        }(std::make_index_sequence<std::tuple_size_v<Tuple>>{});
    }
}
template <typename T> void append_aggregate_nodes(const T &value, std::vector<ir::NodeId> &result) {
    if constexpr (PrimitiveSnapshot<T>) {
        result.push_back(value.node());
    } else {
        std::apply([&](const auto &...field) { (append_aggregate_nodes(field, result), ...); }, value.fields_tuple());
    }
}
template <typename T>
T wrap_aggregate(FunctionBuilder &builder, const std::vector<ir::NodeId> &nodes, std::size_t &offset) {
    if constexpr (PrimitiveSnapshot<T>) {
        if (offset >= nodes.size())
            throw BuildFailure{Error{.code = ErrorCode::invalid_program, .message = "aggregate result has too few leaves"}};
        return adopt_value<dsl_value_type_t<T>>(builder, nodes[offset++]);
    } else {
        using Tuple = std::remove_cvref_t<decltype(std::declval<const T &>().fields_tuple())>;
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return T{wrap_aggregate<std::remove_cvref_t<std::tuple_element_t<I, Tuple>>>(builder, nodes, offset)...};
        }(std::make_index_sequence<std::tuple_size_v<Tuple>>{});
    }
}
template <typename T> struct aggregate_callable_layout : std::true_type {
    static std::vector<ir::Type> types() {
        std::vector<ir::Type> result;
        result.reserve(aggregate_leaf_count<T>());
        append_aggregate_types<T>(result);
        return result;
    }
    static T wrap(FunctionBuilder &builder, const std::vector<ir::NodeId> &nodes) {
        std::size_t offset = 0;
        auto result = wrap_aggregate<T>(builder, nodes, offset);
        if (offset != nodes.size())
            throw BuildFailure{Error{.code = ErrorCode::invalid_program, .message = "aggregate result has too many leaves"}};
        return result;
    }
    template <typename V> static std::vector<ir::NodeId> nodes(const V &value) {
        std::vector<ir::NodeId> result;
        result.reserve(aggregate_leaf_count<T>());
        append_aggregate_nodes(value, result);
        return result;
    }
};

template <typename T> struct callable_struct : std::false_type {};
template <DslRecord R> struct callable_struct<R> : aggregate_callable_layout<Value<R>> {};
template <DslData... T> struct callable_struct<Struct<T...>> : aggregate_callable_layout<Struct<T...>> {};

} // namespace runes::dsl::detail
