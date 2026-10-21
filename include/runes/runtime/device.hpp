#pragma once

#include <concepts>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include <runes/runtime/buffer.hpp>
#include <runes/runtime/uniform.hpp>
#include <runes/runtime/command_encoder.hpp>
#include <runes/runtime/texture.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
#include <runes/runtime/sampler.hpp>
#include <runes/runtime/pipeline.hpp>
#include <runes/runtime/submission.hpp>
#include <runes/runtime/stream.hpp>
#include <runes/runtime/swapchain.hpp>

namespace runes {

class Device {
  private:
    std::shared_ptr<detail::DeviceImpl> _impl;

    [[nodiscard]] detail::DeviceImpl &require_impl() const {
        if (!_impl) {
            throw std::logic_error{"cannot allocate resources on an invalid device"};
        }
        return *_impl;
    }

  public:
    Device() = default;
    explicit Device(std::shared_ptr<detail::DeviceImpl> impl) : _impl{std::move(impl)} {}

    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(_impl); }
    [[nodiscard]] std::string name() const { return _impl ? _impl->name() : "invalid"; }
    [[nodiscard]] DeviceId id() const noexcept { return _impl ? _impl->device_id() : 0; }
    [[nodiscard]] DeviceCapabilities capabilities() const { return require_impl().capabilities(); }
    [[nodiscard]] const std::shared_ptr<detail::DeviceImpl> &implementation() const noexcept { return _impl; }
    [[nodiscard]] std::expected<Stream, Error> create_stream() const;
    [[nodiscard]] std::expected<Stream, Error> default_stream() const;
    [[nodiscard]] std::expected<Swapchain, Error> create_swapchain(NativeSurface surface,
                                                                   SwapchainOptions options = {}) const;

    template <DslPrimitive T>
    [[nodiscard]] Buffer<T> create_buffer(std::size_t count, BufferUsage usage = BufferUsage::ordinary) const {
        static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                      "bool buffer elements are deferred beyond Runes v0.1");
        auto &impl = require_impl();
        if (count > std::vector<std::byte>{}.max_size() / sizeof(T)) {
            throw std::length_error{"buffer allocation size exceeds the storage limit"};
        }
        auto state = impl.create_buffer({ir::type_of<T>(), sizeof(T), count, usage});
        return Buffer<T>{std::move(state)};
    }

    // No initialization submission or host wait. The caller must initialize
    // elements before reading them; ordinary create_buffer remains zero-filled.
    template <DslPrimitive T>
    [[nodiscard]] Buffer<T> create_uninitialized_buffer(std::size_t count,
                                                        BufferUsage usage = BufferUsage::ordinary) const {
        static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_, "bool buffer elements are unsupported");
        if (count > std::vector<std::byte>{}.max_size() / sizeof(T))
            throw std::length_error{"buffer allocation size exceeds the storage limit"};
        auto state = require_impl().create_buffer(
            {ir::type_of<T>(), sizeof(T), count, usage, BufferInitialization::uninitialized});
        return Buffer<T>{std::move(state)};
    }

    template <typename T = float4>
    [[nodiscard]] Texture2D<T> create_texture2d(std::uint32_t width, std::uint32_t height) const {
        static_assert(std::same_as<T, float4>, "Runes v0.1 textures currently expose float4 pixels");
        auto &impl = require_impl();
        if (width != 0u && height > std::vector<std::byte>{}.max_size() / sizeof(T) / width) {
            throw std::length_error{"texture allocation size exceeds the storage limit"};
        }
        auto state = impl.create_texture({width, height});
        return Texture2D<T>{std::move(state)};
    }

    template <DslPrimitive T> [[nodiscard]] UniformValue<T> create_uniform(const T &value) const {
        auto state = require_impl().create_buffer({ir::type_of<T>(), sizeof(T), 1});
        auto result = detail::upload_buffer(state, std::as_bytes(std::span{&value, 1}));
        if (!result) {
            throw std::runtime_error{result.error().describe()};
        }
        return UniformValue<T>{std::move(state)};
    }

    [[nodiscard]] Sampler create_sampler(SamplerDesc desc = {}) const {
        auto state = require_impl().create_sampler(
            desc.filter == TextureFilter::linear ? detail::Filter::linear : detail::Filter::nearest,
            desc.address_u == TextureAddressMode::repeat ? detail::AddressMode::repeat
                                                         : detail::AddressMode::clamp_to_edge,
            desc.address_v == TextureAddressMode::repeat ? detail::AddressMode::repeat
                                                         : detail::AddressMode::clamp_to_edge);
        return Sampler{std::move(state)};
    }

    template <DslPrimitive T>
    [[nodiscard]] std::expected<Buffer<T>, Error> create_buffer(std::span<const T> initial,
                                                                BufferUsage usage = BufferUsage::ordinary) const {
        auto buffer = create_buffer<T>(initial.size(), usage);
        if (auto result = buffer.upload(initial); !result) {
            return std::unexpected(result.error());
        }
        return buffer;
    }

    template <DslPrimitive T>
    [[nodiscard]] std::expected<ImmutableBuffer<T>, Error>
    create_immutable_buffer(std::span<const T> initial,
                            ImmutableBufferPolicy policy = ImmutableBufferPolicy::bounded_facts) const {
        static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_, "bool buffer elements are unsupported");
        detail::reject_host_access_during_recording("buffer");
        constexpr auto type = ir::type_of<T>();
        if (initial.size() > std::vector<std::byte>{}.max_size() / sizeof(T))
            throw std::length_error{"buffer allocation size exceeds the storage limit"};
        const bool retain = policy == ImmutableBufferPolicy::bounded_facts &&
                            initial.size() <= immutable_buffer_fact_limit / (type.scalar_count() * sizeof(std::uint32_t));
        std::vector<std::uint32_t> words;
        if (retain) words.reserve(initial.size() * type.scalar_count());
        // Packed semantic words already have the device layout. Only padded
        // vectors/matrices need a second layout buffer with zero-filled padding.
        constexpr bool packed = sizeof(T) == type.scalar_count() * sizeof(std::uint32_t);
        std::vector<std::byte> storage;
        if constexpr (!packed)
            if (retain) storage.resize(initial.size_bytes(), std::byte{0});
        for (std::size_t i = 0; retain && i < initial.size(); ++i) {
            for (unsigned column = 0; column < type.columns; ++column) {
                for (unsigned lane = 0; lane < type.lanes; ++lane) {
                    const auto bits = [&] {
                        if constexpr (is_float_matrix_v<T>)
                            return std::bit_cast<std::uint32_t>(initial[i](lane, column));
                        else if constexpr (is_vec_v<T>)
                            return std::bit_cast<std::uint32_t>(initial[i][lane]);
                        else
                            return std::bit_cast<std::uint32_t>(initial[i]);
                    }();
                    words.push_back(bits);
                    if constexpr (!packed) {
                        const auto offset = i * sizeof(T) + (column * type.column_stride() + lane) * sizeof(bits);
                        std::memcpy(storage.data() + offset, &bits, sizeof(bits));
                    }
                }
            }
        }
        auto state = require_impl().create_buffer(
            {type, sizeof(T), initial.size(), BufferUsage::ordinary, BufferInitialization::uninitialized});
        const auto bytes = !retain ? std::as_bytes(initial)
                           : packed ? std::as_bytes(std::span{words}) : std::span<const std::byte>{storage};
        if (auto uploaded = detail::upload_buffer(state, bytes); !uploaded) return std::unexpected(uploaded.error());
        state->_immutable_words = std::move(words);
        state->_has_immutable_contents = retain;
        state->_immutable = true;
        return ImmutableBuffer<T>{std::move(state)};
    }

    template <typename Definition>
    [[nodiscard]] auto compile(const dsl::Kernel1D<Definition> &kernel, CompileOptions options = {}) const
        -> std::expected<ComputePipeline<1, typename dsl::Kernel1D<Definition>::args_tuple>, Error> {
        return compile_kernel<1, typename dsl::Kernel1D<Definition>::args_tuple>(kernel, options);
    }

    template <typename Definition>
    [[nodiscard]] auto compile(const dsl::Kernel2D<Definition> &kernel, CompileOptions options = {}) const
        -> std::expected<ComputePipeline<2, typename dsl::Kernel2D<Definition>::args_tuple>, Error> {
        return compile_kernel<2, typename dsl::Kernel2D<Definition>::args_tuple>(kernel, options);
    }

    template <typename Definition>
    [[nodiscard]] auto compile(const dsl::Kernel3D<Definition> &kernel, CompileOptions options = {}) const
        -> std::expected<ComputePipeline<3, typename dsl::Kernel3D<Definition>::args_tuple>, Error> {
        return compile_kernel<3, typename dsl::Kernel3D<Definition>::args_tuple>(kernel, options);
    }

    [[nodiscard]] std::expected<Submission, Error> submit(CommandEncoder encoder) const;

    [[nodiscard]] std::expected<RecordedPipeline, Error> compile(const RecordedKernel &kernel,
                                                                 CompileOptions options = {}) const {
        if (!_impl)
            return std::unexpected(
                Error{.code = ErrorCode::backend_unavailable, .message = "cannot compile with an invalid device"});
        if (auto validation =
                detail::validate_captures(kernel.captures(), *kernel.compilation_signature(), kernel.parameter_count(), id());
            !validation)
            return std::unexpected(validation.error());
        auto compiled = _impl->compile(kernel.compilation_signature(), options, kernel.captures(), kernel.recorded_ir_ptr());
        if (!compiled) return std::unexpected(compiled.error());
        return RecordedPipeline{std::move(*compiled), kernel.captures(), kernel.parameter_count()};
    }

  private:
    template <unsigned Dimensions, typename Tuple, typename Kernel>
    [[nodiscard]] std::expected<ComputePipeline<Dimensions, Tuple>, Error>
    compile_kernel(const Kernel &kernel, CompileOptions options) const {
        if (!_impl) {
            return std::unexpected(
                Error{.code = ErrorCode::backend_unavailable, .message = "cannot compile with an invalid device"});
        }
        if (kernel.build_error()) {
            return std::unexpected(*kernel.build_error());
        }
        if (auto validation =
                detail::validate_captures(kernel.captures(), *kernel.compilation_signature(), std::tuple_size_v<Tuple>, id());
            !validation) {
            return std::unexpected(validation.error());
        }
        auto compiled = _impl->compile(kernel.compilation_signature(), options, kernel.captures(), kernel.recorded_ir_ptr());
        if (!compiled) {
            return std::unexpected(compiled.error());
        }
        return ComputePipeline<Dimensions, Tuple>{std::move(*compiled), kernel.captures()};
    }
};

} // namespace runes
