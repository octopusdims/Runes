#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>

#include <runes/graphics/command_encoder.hpp>
#include <runes/graphics/raster_shader.hpp>
#include <runes/graphics/submission.hpp>
#include <runes/runtime.hpp>

namespace runes::graphics {

class Device {
private:
    std::shared_ptr<detail::GraphicsDeviceImpl> _impl;

public:
    Device() = default;
    explicit Device(std::shared_ptr<detail::GraphicsDeviceImpl> impl)
        : _impl{std::move(impl)} {}

    [[nodiscard]] std::string name() const {
        return _impl ? _impl->name() : "invalid graphics device";
    }
    [[nodiscard]] runes::Device compute_device() const {
        return runes::Device{_impl ? _impl->device() : nullptr};
    }

    template<typename Vertex>
        requires(std::is_trivially_copyable_v<Vertex>)
    [[nodiscard]] VertexBuffer<Vertex> create_vertex_buffer(
        std::span<const Vertex> values) const {
        auto state = std::make_shared<detail::VertexBufferState>();
        state->stride = sizeof(Vertex);
        state->count = values.size();
        auto device = compute_device();
        if (!device.valid()) { throw std::logic_error{"invalid graphics device"}; }
        state->storage = device.implementation()->create_buffer({{}, sizeof(Vertex), values.size()});
        if (auto status = runes::detail::upload_buffer(state->storage, std::as_bytes(values)); !status) {
            throw std::runtime_error{status.error().describe()};
        }
        return VertexBuffer<Vertex>{std::move(state)};
    }

    template<GraphicsIndex Index>
    [[nodiscard]] IndexBuffer<Index> create_index_buffer(
        std::span<const Index> values) const {
        auto state = std::make_shared<detail::IndexBufferState>();
        state->type = std::same_as<Index, std::uint16_t>
                          ? detail::IndexType::u16
                          : detail::IndexType::u32;
        state->count = values.size();
        state->bytes.resize(values.size_bytes());
        std::memcpy(state->bytes.data(), values.data(), values.size_bytes());
        for (const auto index : values) {
            if (index > state->max_index) { state->max_index = index; }
        }
        auto device = compute_device();
        if (!device.valid()) { throw std::logic_error{"invalid graphics device"}; }
        state->storage = device.implementation()->create_buffer({{}, sizeof(Index), values.size()});
        if (auto status = runes::detail::upload_buffer(state->storage, std::as_bytes(values)); !status) {
            throw std::runtime_error{status.error().describe()};
        }
        return IndexBuffer<Index>{std::move(state)};
    }

    [[nodiscard]] RenderTarget create_render_target(std::uint32_t width,
                                                     std::uint32_t height) const {
        auto allocator = compute_device();
        return RenderTarget{allocator.create_texture2d<float4>(width, height)};
    }

    [[nodiscard]] DepthTarget create_depth_target(std::uint32_t width,
                                                   std::uint32_t height) const {
        auto state = std::make_shared<detail::DepthTargetState>();
        state->width = width;
        state->height = height;
        auto device = compute_device();
        if (!device.valid()) { throw std::logic_error{"invalid graphics device"}; }
        state->storage = device.implementation()->create_texture(
            {width, height, runes::detail::TextureFormat::depth32float});
        return DepthTarget{std::move(state)};
    }

    template<DslPrimitive T>
    [[nodiscard]] Buffer<T> create_buffer(std::size_t count) const {
        auto allocator = compute_device();
        return allocator.create_buffer<T>(count);
    }

    template<DslPrimitive T>
    [[nodiscard]] std::expected<Buffer<T>, Error> create_buffer(
        std::span<const T> values) const {
        auto allocator = compute_device();
        return allocator.create_buffer<T>(values);
    }

    template<DslPrimitive T>
    [[nodiscard]] UniformValue<T> create_uniform(const T &value) const {
        auto allocator = compute_device();
        return allocator.create_uniform(value);
    }

    template<typename T = float4>
    [[nodiscard]] Texture2D<T> create_texture2d(std::uint32_t width,
                                                std::uint32_t height) const {
        auto allocator = compute_device();
        return allocator.create_texture2d<T>(width, height);
    }

    [[nodiscard]] Sampler create_sampler(SamplerDesc descriptor = {}) const {
        auto allocator = compute_device();
        return allocator.create_sampler(descriptor);
    }

    template<typename Vertex, typename VI, typename VO, typename VR, typename VD,
             typename FI, typename FO, typename FR, typename FD>
    [[nodiscard]] auto compile(const VertexShader<VI, VO, VR, VD> &vertex,
                               const FragmentShader<FI, FO, FR, FD> &fragment,
                               VertexLayout layout,
                               PipelineDesc descriptor = {}) const
        -> std::expected<RenderPipeline<Vertex, VR, FR>, Error> {
        static_assert(detail::stage_link_compatible<VO, FI>::value,
                      "vertex outputs do not satisfy fragment inputs");
        if (!_impl) {
            return std::unexpected(Error{.code = ErrorCode::backend_unavailable,
                                         .message = "invalid graphics device"});
        }
        if (vertex.build_error()) { return std::unexpected(*vertex.build_error()); }
        if (fragment.build_error()) { return std::unexpected(*fragment.build_error()); }
        if (layout.stride() != sizeof(Vertex)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "vertex layout stride does not match Vertex"});
        }
        const auto device_id = compute_device().id();
        if (auto validation = runes::detail::validate_captures(
                vertex.captures(), vertex.ir_function(), VR::size, device_id); !validation) {
            return std::unexpected(validation.error());
        }
        if (auto validation = runes::detail::validate_captures(
                fragment.captures(), fragment.ir_function(), FR::size, device_id); !validation) {
            return std::unexpected(validation.error());
        }
        // Validate the original stage link/layout before removing unreachable
        // code; optimization must not hide an invalid public graphics contract.
        if (auto validation = detail::validate_graphics_pipeline(vertex.ir_function(), fragment.ir_function(), layout); !validation)
            return std::unexpected(validation.error());
        auto prepared_vertex = ir::prepare_function(vertex.ir_ptr(), {.enabled = descriptor.optimize_ir});
        if (!prepared_vertex) return std::unexpected(prepared_vertex.error());
        auto prepared_fragment = ir::prepare_function(fragment.ir_ptr(), {.enabled = descriptor.optimize_ir});
        if (!prepared_fragment) return std::unexpected(prepared_fragment.error());
        auto compiled = _impl->compile(std::move(prepared_vertex->function), std::move(prepared_fragment->function),
                                       std::move(layout), descriptor);
        if (!compiled) { return std::unexpected(compiled.error()); }
        return RenderPipeline<Vertex, VR, FR>{std::move(*compiled), vertex.captures(),
                                               fragment.captures()};
    }

    [[nodiscard]] std::expected<Submission, Error> submit(RenderEncoder encoder) const;
    [[nodiscard]] std::expected<Submission, Error> submit(const Stream &stream, RenderEncoder encoder) const;
    [[nodiscard]] std::expected<void, Error> append(CommandEncoder &commands, RenderEncoder encoder) const;
};

[[nodiscard]] std::expected<Device, Error> create_device();
[[nodiscard]] std::expected<Device, Error> create_device(const runes::Device &device);

} // namespace runes::graphics
