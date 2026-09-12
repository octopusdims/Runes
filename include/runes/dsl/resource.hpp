#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <source_location>
#include <type_traits>
#include <utility>

#include <runes/dsl/builtin.hpp>
#include <runes/dsl/var.hpp>

namespace runes::dsl {

template<typename T, ir::Access Access>
class BufferArg {
private:
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "bool buffer elements are not supported in Runes v0.1");
    detail::FunctionBuilder *_builder{nullptr};
    std::uint32_t _parameter{0};
    std::weak_ptr<const ir::Function> _context;

    friend struct detail::function_traits<void>;
    BufferArg(detail::FunctionBuilder &builder, std::uint32_t parameter) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}

public:
    using element_type = T;
    static constexpr ir::Access access = Access;

    BufferArg() = delete;

    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (_builder == nullptr || current != _builder || !context ||
            context.get() != current->function_ptr().get()) {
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
    [[nodiscard]] const BufferArg *operator->() const noexcept { return this; }


    [[nodiscard]] Var<std::uint32_t> size(
        const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        return detail::materialize<std::uint32_t>(
            builder(), builder().buffer_size(_parameter, location), location);
    }

    [[nodiscard]] Var<T> read(
        const Expr<std::uint32_t> &index,
        const std::source_location &where = std::source_location::current()) const
        requires(Access != ir::Access::write) {
        const auto location = SourceLocation::current(where);
        return detail::materialize<T>(
            builder(), builder().buffer_read(_parameter, index.node(), ir::type_of<T>(), location),
            location);
    }

    template<typename I>
        requires(!detail::is_dsl_value_v<I> && std::convertible_to<I, std::uint32_t> &&
                 Access != ir::Access::write)
    [[nodiscard]] Var<T> read(I index,
                               const std::source_location &where = std::source_location::current()) const {
        return read(detail::literal_expr<std::uint32_t>(static_cast<std::uint32_t>(index)), where);
    }

    template<typename V>
        requires(Access != ir::Access::read &&
                 (detail::is_dsl_value_v<V> || std::convertible_to<V, T>))
    void write(const Expr<std::uint32_t> &index, V &&value,
               const std::source_location &where = std::source_location::current()) const {
        auto expression = detail::as_expr<T>(std::forward<V>(value));
        builder().buffer_write(_parameter, index.node(), expression.node(),
                               SourceLocation::current(where));
    }

    template<typename V>
        requires((std::same_as<T, std::uint32_t> || std::same_as<T, std::int32_t>) &&
                 Access == ir::Access::read_write &&
                 (detail::is_dsl_value_v<V> || std::convertible_to<V, T>))
    [[nodiscard]] Var<T> atomic_fetch_add(
        const Expr<std::uint32_t> &index, V &&value,
        const std::source_location &where = std::source_location::current()) const {
        auto expression = detail::as_expr<T>(std::forward<V>(value));
        const auto location = SourceLocation::current(where);
        return detail::materialize<T>(
            builder(), builder().atomic_fetch_add(_parameter, index.node(), expression.node(),
                                                  ir::type_of<T>(), location), location);
    }

public:
    BufferArg(detail::FunctionBuilder &builder, std::uint32_t parameter,
              std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}
};

template<typename T>
using BufferRead = BufferArg<T, ir::Access::read>;
template<typename T>
using BufferWrite = BufferArg<T, ir::Access::write>;
template<typename T>
using BufferReadWrite = BufferArg<T, ir::Access::read_write>;

template<DslPrimitive T>
class Uniform {
private:
    detail::FunctionBuilder *_builder{nullptr};
    std::uint32_t _parameter{0};
    std::weak_ptr<const ir::Function> _context;

public:
    using element_type = T;
    static constexpr ir::Access access = ir::Access::read;

    Uniform() = delete;

    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (_builder == nullptr || current != _builder || !context ||
            context.get() != current->function_ptr().get()) {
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
    [[nodiscard]] const Uniform *operator->() const noexcept { return this; }

    Uniform(detail::FunctionBuilder &builder, std::uint32_t parameter,
            std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}

    [[nodiscard]] Var<T> value(
        const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        return detail::materialize<T>(
            builder(), builder().uniform_read(_parameter, ir::type_of<T>(), location), location);
    }

    [[nodiscard]] operator Expr<T>() const { return value(); }
};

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
        if (_builder == nullptr || current != _builder || !context ||
            context.get() != current->function_ptr().get()) {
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

    SamplerRef(detail::FunctionBuilder &builder, std::uint32_t parameter,
               std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}

};

template<typename T, ir::Access Access>
class TextureArg {
private:
    static_assert(std::same_as<T, float4>,
                  "Runes v0.1 textures currently expose float4 pixels");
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
        if (_builder == nullptr || current != _builder || !context ||
            context.get() != current->function_ptr().get()) {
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

    TextureArg(detail::FunctionBuilder &builder, std::uint32_t parameter,
               std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}

    [[nodiscard]] BuiltinUInt3 size(
        const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        return BuiltinUInt3{
            .x = detail::materialize<std::uint32_t>(
                builder(), builder().texture_size(_parameter, 0u, location), location),
            .y = detail::materialize<std::uint32_t>(
                builder(), builder().texture_size(_parameter, 1u, location), location),
            .z = detail::literal_expr<std::uint32_t>(1u, location),
        };
    }

    [[nodiscard]] Var<T> read(
        const Expr<uint2> &coordinate,
        const std::source_location &where = std::source_location::current()) const
        requires(Access != ir::Access::write) {
        const auto location = SourceLocation::current(where);
        return detail::materialize<T>(
            builder(), builder().texture_read(_parameter, coordinate.node(),
                                              ir::type_of<T>(), location), location);
    }

    template<typename V>
        requires(Access != ir::Access::read &&
                 (detail::is_dsl_value_v<V> || std::convertible_to<V, T>))
    void write(const Expr<uint2> &coordinate, V &&value,
               const std::source_location &where = std::source_location::current()) const {
        auto expression = detail::as_expr<T>(std::forward<V>(value));
        builder().texture_write(_parameter, coordinate.node(), expression.node(),
                                SourceLocation::current(where));
    }

    template<typename L>
        requires(Access != ir::Access::write &&
                 (detail::is_dsl_value_v<L> || std::convertible_to<L, float>))
    [[nodiscard]] Var<T> sample_level(
        const SamplerRef &sampler, const Expr<float2> &uv, L &&lod,
        const std::source_location &where = std::source_location::current()) const {
        if (&sampler.builder() != &builder()) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                                              .message = "texture and sampler belong to different kernels"}};
        }
        auto level = detail::as_expr<float>(std::forward<L>(lod));
        const auto location = SourceLocation::current(where);
        return detail::materialize<T>(
            builder(), builder().texture_sample_level(
                           _parameter, sampler.parameter(), uv.node(), level.node(),
                           ir::type_of<T>(), location), location);
    }
};

template<typename T>
using TextureRead = TextureArg<T, ir::Access::read>;
template<typename T>
using TextureWrite = TextureArg<T, ir::Access::write>;
template<typename T>
using TextureReadWrite = TextureArg<T, ir::Access::read_write>;


} // namespace runes::dsl
