#pragma once

#include <runes/dsl/texture.hpp>
#include <runes/runtime/capture.hpp>

namespace runes::detail {

template <typename T, runes::ResourceAccess Access>
[[nodiscard]] dsl::TextureArg<T, Access> capture_texture(const rhi::ResourceBinding &binding,
                                                         SourceLocation location = {}) {
    const auto parameter =
        capture_parameter(binding, runes::ParameterKind::texture, runes::type_of<T>(), Access, std::move(location));
    return {dsl::detail::Recorder::current(), parameter, std::in_place};
}

[[nodiscard]] inline dsl::SamplerRef capture_sampler(const rhi::ResourceBinding &binding,
                                                     SourceLocation location = {}) {
    const auto parameter =
        capture_parameter(binding, runes::ParameterKind::sampler, {}, runes::ResourceAccess::read, std::move(location));
    return {dsl::detail::Recorder::current(), parameter, std::in_place};
}

// Registration happens at each operation, so read-only captures do not acquire
// write permissions merely because the runtime handle also supports writes.
template <typename T> class CapturedTexture {
    rhi::ResourceBinding _binding;

  public:
    explicit CapturedTexture(rhi::ResourceBinding binding) : _binding{std::move(binding)} {}
    [[nodiscard]] const CapturedTexture *operator->() const noexcept { return this; }

    template <dsl::detail::ResourceValueArgument<uint2> C>
    [[nodiscard]] auto read(C &&coordinate, const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_texture<T, runes::ResourceAccess::read>(_binding, SourceLocation::current(where));
        return proxy.read(std::forward<C>(coordinate), where);
    }
    template <dsl::detail::ResourceValueArgument<uint2> C, typename V>
        requires(dsl::detail::is_value_v<V> || std::convertible_to<V, T>)
    void write(C &&coordinate, V &&value, const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_texture<T, runes::ResourceAccess::write>(_binding, SourceLocation::current(where));
        proxy.write(std::forward<C>(coordinate), std::forward<V>(value), where);
    }
    template <dsl::detail::ResourceValueArgument<float2> UV, typename L>
        requires(dsl::detail::is_value_v<L> || std::convertible_to<L, float>)
    [[nodiscard]] auto sample_level(const dsl::SamplerRef &sampler, UV &&uv, L &&lod,
                                    const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_texture<T, runes::ResourceAccess::read>(_binding, SourceLocation::current(where));
        return proxy.sample_level(sampler, std::forward<UV>(uv), std::forward<L>(lod), where);
    }
    [[nodiscard]] auto size(const std::source_location &where = std::source_location::current()) const {
        return capture_texture<T, runes::ResourceAccess::read>(_binding, SourceLocation::current(where)).size(where);
    }
};

} // namespace runes::detail
