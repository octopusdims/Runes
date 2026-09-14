#pragma once

#include <runes/raytracing/ray.hpp>
#include <runes/raytracing/hit.hpp>

namespace runes::dsl {

template<typename T> requires(std::same_as<T, Ray> || std::same_as<T, Hit>)
inline void return_at(SourceLocation location, const T &value) {
    auto &builder = detail::FunctionBuilder::current();
    builder.return_values(detail::callable_struct<T>::nodes(builder, value), std::move(location));
}

template<typename T> requires(std::same_as<T, Ray> || std::same_as<T, Hit>)
inline void return_(const T &value,
                    const std::source_location &where = std::source_location::current()) {
    return_at(SourceLocation::current(where), value);
}

} // namespace runes::dsl
