#pragma once
#include <runes/runtime/texture.hpp>
#include <runes/dsl/stmt.hpp>

namespace runes {

// A table is a single captured descriptor array. Its shape is part of the shader;
// the identities of its images are runtime state and do not affect code generation.
template <typename T = float4> class TextureTable {
    static_assert(std::same_as<T, float4>);
    std::shared_ptr<rhi::TextureState> _state;
    explicit TextureTable(std::shared_ptr<rhi::TextureState> state) : _state{std::move(state)} {}
    friend class Device;
  public:
    [[nodiscard]] const TextureTable *operator->() const noexcept { return this; }
    [[nodiscard]] std::uint32_t size() const noexcept {
        return _state ? static_cast<std::uint32_t>(_state->table.size()) : 0;
    }
    template <dsl::detail::ResourceIndexArgument I, dsl::detail::ResourceValueArgument<float2> UV,
              dsl::detail::ResourceValueArgument<float> L>
    [[nodiscard]] dsl::Value<T> sample_level(I &&index, const dsl::SamplerRef &sampler, UV &&uv, L &&lod,
                                             const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = dsl::detail::Recorder::current();
        if (!_state || &sampler.builder() != &owner)
            throw dsl::detail::BuildFailure{Error{.code = ErrorCode::invalid_binding,
                .message = "empty texture table or foreign sampler", .location = location}};
        const auto slot = owner.capture_resource(ParameterKind::texture, type_of<T>(), ResourceAccess::read,
                                                 ResourceLease{_state, _state->device_id}, location, size());
        const auto i = dsl::detail::resource_index(std::forward<I>(index), location);
        const auto coord = dsl::detail::resource_value<float2>(std::forward<UV>(uv), location);
        const auto level = dsl::detail::resource_value<float>(std::forward<L>(lod), location);
        const auto node = owner.texture_sample_level(slot, sampler.parameter(), coord.node(), level.node(),
                                                     type_of<T>(), location, i.node());
        return dsl::detail::materialize<T>(owner, node, location);
    }
    template <dsl::detail::ResourceIndexArgument I, dsl::detail::ResourceValueArgument<float2> UV,
              dsl::detail::ResourceValueArgument<float> L, dsl::detail::ResourceValueArgument<T> F>
    [[nodiscard]] dsl::Value<T> sample_level_or(I &&index, const dsl::SamplerRef &sampler, UV &&uv, L &&lod,
                                                F &&fallback,
                                                const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        const auto i = dsl::detail::resource_index(std::forward<I>(index), location);
        const auto otherwise = dsl::detail::resource_value<T>(std::forward<F>(fallback), location);
        return dsl::if_value(i < size(), [&] { return sample_level(i, sampler, uv, lod, where); },
                             [&] { return otherwise; }, where);
    }
};
} // namespace runes
