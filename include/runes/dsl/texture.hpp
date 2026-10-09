#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <source_location>
#include <type_traits>
#include <utility>
#include <runes/dsl/var.hpp>
#include <runes/dsl/detail/resource_argument.hpp>
#include <runes/dsl/detail/builtin_value.hpp>

namespace runes::dsl {

class SamplerRef {
  private:
    detail::FunctionBuilder *_builder{nullptr};
    std::uint32_t _parameter{0};
    std::weak_ptr<const ir::Function> _context;

  public:
    SamplerRef() = delete;

    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (_builder == nullptr || current != _builder || !context || context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{Error{
                .code = ErrorCode::invalid_program,
                .message = "resource proxy belongs to a different or expired recording context",
            }};
        }
        return *_builder;
    }
    [[nodiscard]] std::uint32_t parameter() const {
        (void)builder();
        return _parameter;
    }
    [[nodiscard]] const SamplerRef *operator->() const noexcept { return this; }

    SamplerRef(detail::FunctionBuilder &builder, std::uint32_t parameter, std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}
};

template <typename T, ir::Access Access> class TextureArg {
  private:
    static_assert(std::same_as<T, float4>, "Runes v0.1 textures currently expose float4 pixels");
    detail::FunctionBuilder *_builder{nullptr};
    std::uint32_t _parameter{0};
    std::weak_ptr<const ir::Function> _context;

  public:
    using element_type = T;
    static constexpr ir::Access access = Access;

    TextureArg() = delete;

    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (_builder == nullptr || current != _builder || !context || context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{Error{
                .code = ErrorCode::invalid_program,
                .message = "resource proxy belongs to a different or expired recording context",
            }};
        }
        return *_builder;
    }
    [[nodiscard]] std::uint32_t parameter() const {
        (void)builder();
        return _parameter;
    }
    [[nodiscard]] const TextureArg *operator->() const noexcept { return this; }

    TextureArg(detail::FunctionBuilder &builder, std::uint32_t parameter, std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}

    [[nodiscard]] BuiltinUInt3 size(const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        return BuiltinUInt3{
            .x = detail::materialize<std::uint32_t>(builder(), builder().texture_size(_parameter, 0u, location),
                                                    location),
            .y = detail::materialize<std::uint32_t>(builder(), builder().texture_size(_parameter, 1u, location),
                                                    location),
            .z = detail::literal_value<std::uint32_t>(1u, location),
        };
    }

    template <detail::ResourceValueArgument<uint2> C>
        requires(Access != ir::Access::write)
    [[nodiscard]] Value<T> read(C &&coordinate,
                                const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = builder();
        auto position = detail::resource_value<uint2>(std::forward<C>(coordinate), location);
        return detail::materialize<T>(
            owner, owner.texture_read(_parameter, position.node(), ir::type_of<T>(), location), location);
    }

    template <detail::ResourceValueArgument<uint2> C, typename V>
        requires(Access != ir::Access::read && (detail::is_value_v<V> || std::convertible_to<V, T>))
    void write(C &&coordinate, V &&value, const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = builder();
        auto position = detail::resource_value<uint2>(std::forward<C>(coordinate), location);
        auto expression = detail::as_value<T>(std::forward<V>(value));
        owner.texture_write(_parameter, position.node(), expression.node(), location);
    }

    template <detail::ResourceValueArgument<float2> UV, typename L>
        requires(Access != ir::Access::write && (detail::is_value_v<L> || std::convertible_to<L, float>))
    [[nodiscard]] Value<T> sample_level(const SamplerRef &sampler, UV &&uv, L &&lod,
                                        const std::source_location &where = std::source_location::current()) const {
        auto &owner = builder();
        if (&sampler.builder() != &owner) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                                             .message = "texture and sampler belong to different kernels"}};
        }
        const auto location = SourceLocation::current(where);
        auto position = detail::resource_value<float2>(std::forward<UV>(uv), location);
        auto level = detail::as_value<float>(std::forward<L>(lod));
        return detail::materialize<T>(owner,
                                      owner.texture_sample_level(_parameter, sampler.parameter(), position.node(),
                                                                 level.node(), ir::type_of<T>(), location),
                                      location);
    }
};

template <typename T> using TextureRead = TextureArg<T, ir::Access::read>;
template <typename T> using TextureWrite = TextureArg<T, ir::Access::write>;
template <typename T> using TextureReadWrite = TextureArg<T, ir::Access::read_write>;

} // namespace runes::dsl
