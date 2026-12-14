#pragma once

#include <concepts>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <memory>
#include <mutex>
#include <typeindex>
#include <unordered_map>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include <runes/runtime/buffer.hpp>
#include <runes/runtime/uniform.hpp>
#include <runes/runtime/command_encoder.hpp>
#include <runes/runtime/texture.hpp>
#include <runes/runtime/texture_table.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
#include <runes/runtime/sampler.hpp>
#include <runes/runtime/pipeline.hpp>
#include <runes/runtime/binding_table.hpp>
#include <runes/runtime/submission.hpp>
#include <runes/runtime/stream.hpp>
#include <runes/runtime/swapchain.hpp>

namespace runes {

class Device {
  private:
    std::shared_ptr<rhi::DeviceImpl> _impl;
    // Owned by host device handles only. A compiled shader may retain the
    // backend, so storing this registry in DeviceImpl would form a cycle.
    struct Libraries {
        std::mutex mutex;
        std::unordered_map<std::type_index, std::shared_ptr<void>> entries;
    };
    std::shared_ptr<Libraries> _libraries;

    [[nodiscard]] rhi::DeviceImpl &require_impl() const {
        if (!_impl) {
            throw std::logic_error{"cannot allocate resources on an invalid device"};
        }
        return *_impl;
    }

  public:
    Device() = default;
    explicit Device(std::shared_ptr<rhi::DeviceImpl> impl) : _impl{std::move(impl)}, _libraries{std::make_shared<Libraries>()} {}

    // Copies of a device share application-defined program libraries. Library
    // entries must not retain the host Device or scene resources.
    template <typename Library> [[nodiscard]] Library &program_library() const {
        (void)require_impl();
        std::lock_guard guard{_libraries->mutex};
        auto &entry = _libraries->entries[typeid(Library)];
        if (!entry) entry = std::make_shared<Library>();
        return *static_cast<Library *>(entry.get());
    }

    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(_impl); }
    [[nodiscard]] std::string name() const { return _impl ? _impl->name() : "invalid"; }
    [[nodiscard]] DeviceId id() const noexcept { return _impl ? _impl->device_id() : 0; }
    [[nodiscard]] DeviceCapabilities capabilities() const { return require_impl().capabilities(); }
    [[nodiscard]] const std::shared_ptr<rhi::DeviceImpl> &implementation() const noexcept { return _impl; }
    [[nodiscard]] std::expected<Stream, Error> create_stream() const;
    [[nodiscard]] std::expected<Stream, Error> default_stream() const;
    [[nodiscard]] std::expected<Swapchain, Error> create_swapchain(NativeSurface surface,
                                                                   SwapchainOptions options = {}) const;

    template <DataType T>
    [[nodiscard]] Buffer<T> create_buffer(std::size_t count, BufferUsage usage = BufferUsage::ordinary) const {
        static_assert(runes::type_of<T>().scalar != runes::ScalarKind::bool_,
                      "bool buffer elements are deferred beyond Runes v0.1");
        auto &impl = require_impl();
        if (count > std::vector<std::byte>{}.max_size() / detail::storage_stride<T>) {
            throw std::length_error{"buffer allocation size exceeds the storage limit"};
        }
        auto state = impl.create_buffer({runes::type_of<T>(), detail::storage_stride<T>, count, usage});
        return Buffer<T>{std::move(state)};
    }

    // No initialization submission or host wait. The caller must initialize
    // elements before reading them; ordinary create_buffer remains zero-filled.
    template <DataType T>
    [[nodiscard]] Buffer<T> create_uninitialized_buffer(std::size_t count,
                                                        BufferUsage usage = BufferUsage::ordinary) const {
        static_assert(runes::type_of<T>().scalar != runes::ScalarKind::bool_, "bool buffer elements are unsupported");
        if (count > std::vector<std::byte>{}.max_size() / detail::storage_stride<T>)
            throw std::length_error{"buffer allocation size exceeds the storage limit"};
        auto state = require_impl().create_buffer(
            {runes::type_of<T>(), detail::storage_stride<T>, count, usage, BufferInitialization::uninitialized});
        return Buffer<T>{std::move(state)};
    }

    template <typename T = float4>
    [[nodiscard]] Texture2D<T> create_texture2d(std::uint32_t width, std::uint32_t height, std::uint32_t mip_count = 1) const {
        static_assert(std::same_as<T, float4>, "Runes v0.1 textures currently expose float4 pixels");
        auto &impl = require_impl();
        if (width != 0u && height > std::vector<std::byte>{}.max_size() / detail::storage_stride<T> / width) {
            throw std::length_error{"texture allocation size exceeds the storage limit"};
        }
        const rhi::TextureDesc desc{width, height, rhi::TextureFormat::rgba32float, mip_count};
        (void)desc.storage_bytes();
        auto state = impl.create_texture(desc);
        if (!state || state->mip_count != mip_count) throw std::runtime_error{"backend failed to allocate mip chain"};
        return Texture2D<T>{std::move(state)};
    }

    [[nodiscard]] TextureTableFeatures texture_table_features() const { return capabilities().texture_tables; }
    [[nodiscard]] std::expected<TextureTable<float4>, Error>
    create_texture_table(std::span<const Texture2D<float4>> images) const {
        const auto features = texture_table_features();
        if (!features.supported || !features.enabled)
            return std::unexpected(Error{.code = ErrorCode::unsupported, .message = "texture tables unavailable on this device"});
        if (images.empty() || images.size() > features.max_count)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "invalid texture table length"});
        auto state = std::make_shared<rhi::TextureState>();
        rhi::initialize_resource(*state, rhi::TextureDesc{}, _impl);
        state->table.reserve(images.size());
        for (const auto &image : images) {
            if (!image.width() || !image.height() || image._state->device_id != id())
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                              .message = "texture table entries must be nonempty images on this device"});
            state->table.push_back(image._state);
        }
        return TextureTable<float4>{std::move(state)};
    }

    template <DataType T> [[nodiscard]] UniformValue<T> create_uniform(const T &value) const {
        auto state = require_impl().create_buffer({runes::type_of<T>(), detail::storage_stride<T>, 1,
                                                   BufferUsage::ordinary, BufferInitialization::uninitialized});
        auto bytes = detail::pack_storage(std::span{&value, 1});
        auto result = rhi::upload_buffer(state, std::move(bytes));
        if (!result) {
            throw std::runtime_error{result.error().describe()};
        }
        return UniformValue<T>{std::move(state)};
    }

    [[nodiscard]] Sampler create_sampler(SamplerDesc desc = {}) const {
        auto state = require_impl().create_mip_sampler(
            desc.filter == TextureFilter::linear ? rhi::Filter::linear : rhi::Filter::nearest,
            desc.address_u == TextureAddressMode::repeat ? rhi::AddressMode::repeat : rhi::AddressMode::clamp_to_edge,
            desc.address_v == TextureAddressMode::repeat ? rhi::AddressMode::repeat : rhi::AddressMode::clamp_to_edge,
            desc.mip_filter == TextureFilter::linear ? rhi::Filter::linear : rhi::Filter::nearest);
        return Sampler{std::move(state)};
    }

    template <DataType T>
    [[nodiscard]] std::expected<Buffer<T>, Error> create_buffer(std::span<const T> initial,
                                                                BufferUsage usage = BufferUsage::ordinary) const {
        // The complete upload finishes before this handle can escape.
        auto buffer = create_uninitialized_buffer<T>(initial.size(), usage);
        if (auto result = buffer.upload(initial); !result) {
            return std::unexpected(result.error());
        }
        return buffer;
    }

    template <DataType T>
    [[nodiscard]] std::expected<ImmutableBuffer<T>, Error>
    create_immutable_buffer(std::span<const T> initial,
                            ImmutableBufferPolicy policy = ImmutableBufferPolicy::bounded_facts) const {
        static_assert(runes::type_of<T>().scalar != runes::ScalarKind::bool_, "bool buffer elements are unsupported");
        detail::reject_host_access_during_recording("buffer");
        constexpr auto type = runes::type_of<T>();
        if (initial.size() > std::vector<std::byte>{}.max_size() / detail::storage_stride<T>)
            throw std::length_error{"buffer allocation size exceeds the storage limit"};
        const bool retain =
            policy == ImmutableBufferPolicy::bounded_facts && type.scalar_count() != 0 &&
            initial.size() <= immutable_buffer_fact_limit / (type.scalar_count() * sizeof(std::uint32_t));
        auto words = retain ? detail::semantic_words(initial) : std::vector<std::uint32_t>{};
        auto bytes = detail::pack_storage(initial);
        auto state = require_impl().create_buffer({type, detail::storage_stride<T>, initial.size(),
                                                   BufferUsage::ordinary, BufferInitialization::uninitialized});
        if (auto uploaded = rhi::upload_buffer(state, std::move(bytes)); !uploaded)
            return std::unexpected(uploaded.error());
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

    template<unsigned Dimensions, typename Contract, typename Definition>
    [[nodiscard]] auto compile(const dsl::ResourceKernel<Dimensions, Contract, Definition> &kernel,
                               CompileOptions options = {}) const
        -> std::expected<ResourceComputePipeline<Dimensions, Contract>, Error> {
        if (options.diagnostics) *options.diagnostics = {};
        if (!_impl) return std::unexpected(
            Error{.code = ErrorCode::backend_unavailable, .message = "cannot compile with an invalid device"});
        if (kernel.build_error()) return std::unexpected(*kernel.build_error());
        auto recorded = runes::Kernel::create(kernel.recording());
        if (!recorded) return std::unexpected(recorded.error());
        if (auto validation = detail::validate_captures(recorded->captures(), recorded->signature().parameters,
                                                       recorded->parameter_count(), id());
            !validation)
            return std::unexpected(validation.error());
        auto compiled = _impl->compile(*recorded, options);
        if (!compiled) return std::unexpected(compiled.error());
        return ResourceComputePipeline<Dimensions, Contract>{std::move(*compiled), recorded->captures()};
    }

    [[nodiscard]] std::expected<Submission, Error> submit(CommandEncoder encoder) const;

    [[nodiscard]] std::expected<DynamicPipeline, Error> compile(const Kernel &kernel,
                                                                CompileOptions options = {}) const {
        if (options.diagnostics) *options.diagnostics = {};
        if (!_impl)
            return std::unexpected(
                Error{.code = ErrorCode::backend_unavailable, .message = "cannot compile with an invalid device"});
        if (auto validation = detail::validate_captures(kernel.captures(), kernel.signature().parameters,
                                                        kernel.parameter_count(), id());
            !validation)
            return std::unexpected(validation.error());
        auto compiled = _impl->compile(kernel, options);
        if (!compiled) return std::unexpected(compiled.error());
        return DynamicPipeline{std::move(*compiled), kernel.captures(), kernel.parameter_count()};
    }

  private:
    template <unsigned Dimensions, typename Tuple, typename Kernel>
    [[nodiscard]] std::expected<ComputePipeline<Dimensions, Tuple>, Error>
    compile_kernel(const Kernel &kernel, CompileOptions options) const {
        if (options.diagnostics) *options.diagnostics = {};
        if (!_impl) {
            return std::unexpected(
                Error{.code = ErrorCode::backend_unavailable, .message = "cannot compile with an invalid device"});
        }
        if (kernel.build_error()) {
            return std::unexpected(*kernel.build_error());
        }
        auto recorded = runes::Kernel::create(kernel.recording());
        if (!recorded) return std::unexpected(recorded.error());
        if (auto validation = detail::validate_captures(recorded->captures(), recorded->signature().parameters,
                                                        recorded->parameter_count(), id());
            !validation) {
            return std::unexpected(validation.error());
        }
        auto compiled = _impl->compile(*recorded, options);
        if (!compiled) {
            return std::unexpected(compiled.error());
        }
        return ComputePipeline<Dimensions, Tuple>{std::move(*compiled), recorded->captures()};
    }
};

} // namespace runes
