#pragma once

#include <type_traits>
#include <utility>
#include <vector>
#include <runes/dsl/struct.hpp>

namespace runes::dsl::detail {

template<typename T> struct callable_struct : std::false_type {};
template<DslPrimitive... T> struct callable_struct<Struct<T...>> : std::true_type {
    static std::vector<ir::Type> types() { return {ir::type_of<T>()...}; }
    template<std::size_t... I>
    static Struct<T...> wrap(FunctionBuilder &builder, const std::vector<ir::NodeId> &nodes,
                               std::index_sequence<I...>) {
        return Struct<T...>{adopt_value<T>(builder, nodes[I])...};
    }
    static Struct<T...> wrap(FunctionBuilder &builder, const std::vector<ir::NodeId> &nodes) {
        return wrap(builder, nodes, std::index_sequence_for<T...>{});
    }
    template<typename Value, std::size_t... I>
    static std::vector<ir::NodeId> nodes(FunctionBuilder &builder, Value &&value,
                                        std::index_sequence<I...>) {
        std::vector<ir::NodeId> result;
        const auto member = [&](const auto &v) {
            if (&v.builder() != &builder) {
                throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                         .message = "Callable value belongs to another recording context"}};
            }
            result.push_back(v.node());
        };
        (member(value.template get<I>()), ...);
        return result;
    }
    template<typename Value>
    static std::vector<ir::NodeId> nodes(FunctionBuilder &builder, Value &&value) {
        return nodes(builder, std::forward<Value>(value), std::index_sequence_for<T...>{});
    }
};

} // namespace runes::dsl::detail
