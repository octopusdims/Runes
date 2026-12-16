#pragma once

#include <runes/dsl/buffer.hpp>
#include <runes/runtime/capture.hpp>

namespace runes::detail {

template <typename T, runes::ResourceAccess Access>
[[nodiscard]] dsl::BufferArg<T, Access> capture_buffer(const rhi::ResourceBinding &binding,
                                                       SourceLocation location = {}) {
    const auto parameter =
        capture_parameter(binding, runes::ParameterKind::buffer, runes::type_of<T>(), Access, std::move(location));
    return {dsl::detail::Recorder::current(), parameter, std::in_place};
}

template <DataType T>
[[nodiscard]] dsl::Uniform<T> capture_uniform(const rhi::ResourceBinding &binding, SourceLocation location = {}) {
    const auto parameter = capture_parameter(binding, runes::ParameterKind::uniform, runes::type_of<T>(),
                                             runes::ResourceAccess::read, std::move(location));
    return {dsl::detail::Recorder::current(), parameter, std::in_place};
}

// Registration happens at each operation, so read-only captures do not acquire
// write permissions merely because the runtime handle also supports writes.
template <DataType Root, dsl::detail::StorageKind Kind, bool Writable> class CapturedStorageAccess {
    rhi::ResourceBinding _binding;
    std::weak_ptr<const ast::Function> _context;
    ast::ExprId _index;

    template <runes::ResourceAccess Mode> auto access(SourceLocation location) const {
        auto &builder = dsl::detail::Recorder::current();
        const auto context = _context.lock();
        if (!context || context.get() != &builder.function())
            throw dsl::detail::BuildFailure{
                Error{.code = ErrorCode::invalid_program,
                      .message = "captured storage reference belongs to a different or expired recording context",
                      .location = std::move(location)}};
        constexpr auto kind =
            Kind == dsl::detail::StorageKind::uniform ? runes::ParameterKind::uniform : runes::ParameterKind::buffer;
        const auto parameter = capture_parameter(_binding, kind, runes::type_of<Root>(), Mode, std::move(location));
        return dsl::detail::StorageAccess<Kind, Mode>{builder, parameter, _index};
    }

  public:
    static constexpr bool readable = true;
    static constexpr bool writable = Writable;
    CapturedStorageAccess(rhi::ResourceBinding binding, ast::ExprId index = ast::invalid_expr)
        : _binding{std::move(binding)}, _context{dsl::detail::Recorder::current().function_ptr()}, _index{index} {}
    template <DataType T> auto read(std::uint32_t offset, const std::source_location &where) const {
        return access<runes::ResourceAccess::read>(SourceLocation::current(where)).template read<T>(offset, where);
    }
    template <DataType T>
    void write(std::uint32_t offset, const dsl::Value<T> &value, const std::source_location &where) const
        requires(Writable)
    {
        access<runes::ResourceAccess::write>(SourceLocation::current(where)).template write<T>(offset, value, where);
    }
};

template <typename T, bool Writable = true> class CapturedBuffer {
    rhi::ResourceBinding _binding;

  public:
    explicit CapturedBuffer(rhi::ResourceBinding binding) : _binding{std::move(binding)} {}
    [[nodiscard]] const CapturedBuffer *operator->() const noexcept { return this; }

    [[nodiscard]] auto operator[](dsl::detail::BufferIndex index) const {
        using View = CapturedStorageAccess<T, dsl::detail::StorageKind::buffer, Writable>;
        return dsl::StorageRef<T, View>{View{_binding, index.value.node(index.where)}};
    }
    template <dsl::detail::ResourceIndexArgument I>
    [[nodiscard]] auto at(I &&index, const std::source_location &where = std::source_location::current()) const {
        return (*this)[dsl::detail::BufferIndex{std::forward<I>(index), where}];
    }
#if defined(__cpp_multidimensional_subscript)
    template <dsl::detail::ResourceIndexArgument I>
    [[nodiscard]] auto operator[](I &&index, const std::source_location &where) const {
        return at(std::forward<I>(index), where);
    }
#endif

    template <dsl::detail::ResourceIndexArgument I>
    [[nodiscard]] auto read(I &&index, const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_buffer<T, runes::ResourceAccess::read>(_binding, SourceLocation::current(where));
        return proxy.read(std::forward<I>(index), where);
    }
    template <dsl::detail::ResourceIndexArgument I, dsl::detail::ResourceValueArgument<T> F>
    [[nodiscard]] auto read_or(I &&index, F &&fallback,
                               const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_buffer<T, runes::ResourceAccess::read>(_binding, SourceLocation::current(where));
        return proxy.read_or(std::forward<I>(index), std::forward<F>(fallback), where);
    }
    template <dsl::detail::ResourceIndexArgument I, typename V>
        requires Writable && dsl::detail::UseMatchingElementTypeOrExplicitCast<T, V>
    void write(I &&index, V &&value, const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_buffer<T, runes::ResourceAccess::write>(_binding, SourceLocation::current(where));
        proxy.write(std::forward<I>(index), std::forward<V>(value), where);
    }
    template <dsl::detail::ResourceIndexArgument I, typename V>
        requires(Writable &&
                 (std::same_as<T, std::uint32_t> || std::same_as<T, std::int32_t> || std::same_as<T, float>) &&
                 dsl::detail::field_initializable<T, V>())
    [[nodiscard]] auto atomic_fetch_add(I &&index, V &&value,
                                        const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_buffer<T, runes::ResourceAccess::read_write>(_binding, SourceLocation::current(where));
        return proxy.atomic_fetch_add(std::forward<I>(index), std::forward<V>(value), where);
    }
    [[nodiscard]] auto size(const std::source_location &where = std::source_location::current()) const {
        return capture_buffer<T, runes::ResourceAccess::read>(_binding, SourceLocation::current(where)).size(where);
    }
};

template <DataType T> class CapturedUniform {
    rhi::ResourceBinding _binding;

  public:
    explicit CapturedUniform(rhi::ResourceBinding binding) : _binding{std::move(binding)} {}
    [[nodiscard]] const CapturedUniform *operator->() const noexcept { return this; }
    [[nodiscard]] auto ref() const {
        using View = CapturedStorageAccess<T, dsl::detail::StorageKind::uniform, false>;
        return dsl::StorageRef<T, View>{View{_binding}};
    }
    [[nodiscard]] auto value(const std::source_location &where = std::source_location::current()) const {
        return capture_uniform<T>(_binding, SourceLocation::current(where)).value(where);
    }
    [[nodiscard]] operator dsl::Value<T>() const { return value(); }
};

} // namespace runes::detail
