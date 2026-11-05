#pragma once

#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include <runes/dsl/var.hpp>

namespace runes::dsl::detail {

template <typename A, typename T>
concept ResourceValueArgument =
    std::same_as<std::remove_cvref_t<A>, T> || std::same_as<std::remove_cvref_t<A>, Value<T>> ||
    std::same_as<std::remove_cvref_t<A>, Var<T>>;

template <typename I>
concept HostResourceIndex = std::integral<std::remove_cvref_t<I>> && !std::same_as<std::remove_cvref_t<I>, bool>;

template <typename I>
concept ResourceIndexArgument = HostResourceIndex<I> || ResourceValueArgument<I, std::uint32_t>;

// Host arguments stay literal nodes: converting an index or coordinate must not
// create an extra local or change how often the resource operation executes.
template <ResourceIndexArgument I>
[[nodiscard]] Value<std::uint32_t> resource_index(I &&index, SourceLocation location) {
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
                .code = ErrorCode::invalid_binding,
                .message = "resource index must be in [0, UINT32_MAX]",
                .location = std::move(location),
            }};
        }
        return literal_value<std::uint32_t>(static_cast<std::uint32_t>(index), std::move(location));
    } else {
        return as_value<std::uint32_t>(std::forward<I>(index));
    }
}

template <DslPrimitive T, ResourceValueArgument<T> A>
[[nodiscard]] Value<T> resource_value(A &&value, SourceLocation location) {
    if constexpr (std::same_as<std::remove_cvref_t<A>, T>) {
        return literal_value<T>(std::forward<A>(value), std::move(location));
    } else {
        return as_value<T>(std::forward<A>(value));
    }
}

} // namespace runes::dsl::detail
