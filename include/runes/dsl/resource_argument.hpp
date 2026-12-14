#pragma once

#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include <runes/dsl/var.hpp>

namespace runes::dsl::detail {

// Named constraints are also the C++23 diagnostics for invalid resource operations.
template <ResourceAccess Access>
concept UseBufferReadOrReadWrite = Access != ResourceAccess::write;
template <ResourceAccess Access>
concept UseBufferWriteOrReadWrite = Access != ResourceAccess::read;
template <typename T, typename V>
concept UseMatchingElementTypeOrExplicitCast = field_initializable<T, V>();

template <typename A, typename T>
concept ResourceValueArgument =
    std::same_as<std::remove_cvref_t<A>, T> || (is_dsl_value_v<A> && std::same_as<dsl_value_type_t<A>, T>);

template <typename I>
concept HostResourceIndex = std::integral<std::remove_cvref_t<I>> && !std::same_as<std::remove_cvref_t<I>, bool>;

template <typename I>
concept ResourceIndexArgument = HostResourceIndex<I> || ResourceValueArgument<I, std::uint32_t>;

// Host arguments stay literal nodes: converting an index or coordinate must not
// create an extra local or change how often the resource operation executes.
template <ResourceIndexArgument I>
[[nodiscard]] Value<std::uint32_t> checked_index(I &&index, const SourceLocation &location,
                                                 bool loop_bound = false) {
    if constexpr (HostResourceIndex<I>) {
        using Integer = std::remove_cvref_t<I>;
        bool invalid = false;
        if constexpr (std::is_signed_v<Integer>) {
            invalid = index < 0;
        }
        if constexpr (std::numeric_limits<Integer>::digits > 32) {
            invalid |= index > static_cast<Integer>(std::numeric_limits<std::uint32_t>::max());
        }
        if (invalid) {
            throw BuildFailure{Error{
                .code = loop_bound ? ErrorCode::invalid_control_flow : ErrorCode::invalid_binding,
                .message = loop_bound ? "for_ bounds and step must be in [0, UINT32_MAX]"
                                      : "resource index must be in [0, UINT32_MAX]",
                .location = location,
            }};
        }
        return literal_value<std::uint32_t>(static_cast<std::uint32_t>(index), location);
    } else {
        return as_value<std::uint32_t>(std::forward<I>(index));
    }
}

template <ResourceIndexArgument I>
[[nodiscard]] Value<std::uint32_t> resource_index(I &&index, const SourceLocation &location) {
    return checked_index(std::forward<I>(index), location);
}

template <DslPrimitive T, ResourceValueArgument<T> A>
[[nodiscard]] Value<T> resource_value(A &&value, const SourceLocation &location) {
    if constexpr (std::same_as<std::remove_cvref_t<A>, T>) {
        return literal_value<T>(std::forward<A>(value), location);
    } else {
        return as_value<T>(std::forward<A>(value));
    }
}

} // namespace runes::dsl::detail
