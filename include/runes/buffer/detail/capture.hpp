#pragma once

#include <runes/buffer/access.hpp>
#include <runes/runtime/detail/capture.hpp>

namespace runes::detail {

template<typename T, ir::Access Access>
[[nodiscard]] dsl::BufferArg<T, Access> capture_buffer(
    const ResourceBinding &binding, SourceLocation location = {}) {
    const auto parameter = capture_parameter(binding, ir::ParameterKind::buffer,
                                              ir::type_of<T>(), Access, std::move(location));
    return {dsl::detail::FunctionBuilder::current(), parameter, std::in_place};
}

template<DslPrimitive T>
[[nodiscard]] dsl::Uniform<T> capture_uniform(
    const ResourceBinding &binding, SourceLocation location = {}) {
    const auto parameter = capture_parameter(binding, ir::ParameterKind::uniform,
                                              ir::type_of<T>(), ir::Access::read, std::move(location));
    return {dsl::detail::FunctionBuilder::current(), parameter, std::in_place};
}

// Registration happens at each operation, so read-only captures do not acquire
// write permissions merely because the runtime handle also supports writes.
template<typename T>
class CapturedBuffer {
    ResourceBinding _binding;

public:
    explicit CapturedBuffer(ResourceBinding binding) : _binding{std::move(binding)} {}
    [[nodiscard]] const CapturedBuffer *operator->() const noexcept { return this; }

    template<dsl::detail::ResourceIndexArgument I>
    [[nodiscard]] auto read(I &&index,
        const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_buffer<T, ir::Access::read>(_binding, SourceLocation::current(where));
        return proxy.read(std::forward<I>(index), where);
    }
    template<dsl::detail::ResourceIndexArgument I, typename V>
        requires(dsl::detail::is_value_v<V> || std::convertible_to<V, T>)
    void write(I &&index, V &&value,
        const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_buffer<T, ir::Access::write>(_binding, SourceLocation::current(where));
        proxy.write(std::forward<I>(index),
                    std::forward<V>(value), where);
    }
    template<dsl::detail::ResourceIndexArgument I, typename V>
        requires((std::same_as<T, std::uint32_t> || std::same_as<T, std::int32_t> ||
                  std::same_as<T, float>) &&
                 (dsl::detail::is_value_v<V> || std::convertible_to<V, T>))
    [[nodiscard]] auto atomic_fetch_add(I &&index, V &&value,
        const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_buffer<T, ir::Access::read_write>(_binding, SourceLocation::current(where));
        return proxy.atomic_fetch_add(std::forward<I>(index),
                                       std::forward<V>(value), where);
    }
    [[nodiscard]] auto size(
        const std::source_location &where = std::source_location::current()) const {
        return capture_buffer<T, ir::Access::read>(_binding, SourceLocation::current(where)).size(where);
    }
};

template<DslPrimitive T>
class CapturedUniform {
    ResourceBinding _binding;

public:
    explicit CapturedUniform(ResourceBinding binding) : _binding{std::move(binding)} {}
    [[nodiscard]] const CapturedUniform *operator->() const noexcept { return this; }
    [[nodiscard]] auto value(
        const std::source_location &where = std::source_location::current()) const {
        return capture_uniform<T>(_binding, SourceLocation::current(where)).value(where);
    }
    [[nodiscard]] operator dsl::Value<T>() const { return value(); }
};

} // namespace runes::detail
