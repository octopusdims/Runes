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
#include <runes/graphics/structured.hpp>
#include <runes/graphics/submission.hpp>
#include <runes/runtime.hpp>

namespace runes::graphics {

class Device {
  private:
    std::shared_ptr<GraphicsDeviceImpl> _impl;
    [[nodiscard]] std::expected<std::shared_ptr<RenderPipelineImpl>, Error> compile_entries(
        const RecordedEntry &vertex, const RecordedEntry &fragment, VertexLayout layout,
        PipelineDesc descriptor, CompileOptions options) const;

  public:
    Device() = default;
    explicit Device(std::shared_ptr<GraphicsDeviceImpl> impl) : _impl{std::move(impl)} {}

    [[nodiscard]] std::string name() const { return _impl ? _impl->name() : "invalid graphics device"; }
    [[nodiscard]] runes::Device compute_device() const { return runes::Device{_impl ? _impl->device() : nullptr}; }

    template <typename Vertex>
        requires(std::is_trivially_copyable_v<Vertex>)
    [[nodiscard]] VertexBuffer<Vertex> create_vertex_buffer(std::span<const Vertex> values) const {
        auto state = std::make_shared<VertexBufferState>();
        state->stride = sizeof(Vertex);
        state->count = values.size();
        auto device = compute_device();
        if (!device.valid()) {
            throw std::logic_error{"invalid graphics device"};
        }
        state->storage = device.implementation()->create_buffer(
            {{}, sizeof(Vertex), values.size(), BufferUsage::ordinary, BufferInitialization::uninitialized});
        if (auto status = runes::rhi::upload_buffer(state->storage, std::as_bytes(values)); !status) {
            throw std::runtime_error{status.error().describe()};
        }
        return VertexBuffer<Vertex>{std::move(state)};
    }

    template <GraphicsIndex Index>
    [[nodiscard]] IndexBuffer<Index> create_index_buffer(std::span<const Index> values) const {
        auto state = std::make_shared<IndexBufferState>();
        state->type = std::same_as<Index, std::uint16_t> ? IndexType::u16 : IndexType::u32;
        state->count = values.size();
        state->bytes.resize(values.size_bytes());
        std::memcpy(state->bytes.data(), values.data(), values.size_bytes());
        for (const auto index : values) {
            if (index > state->max_index) {
                state->max_index = index;
            }
        }
        auto device = compute_device();
        if (!device.valid()) {
            throw std::logic_error{"invalid graphics device"};
        }
        state->storage = device.implementation()->create_buffer(
            {{}, sizeof(Index), values.size(), BufferUsage::ordinary, BufferInitialization::uninitialized});
        if (auto status = runes::rhi::upload_buffer(state->storage, std::as_bytes(values)); !status) {
            throw std::runtime_error{status.error().describe()};
        }
        return IndexBuffer<Index>{std::move(state)};
    }

    [[nodiscard]] RenderTarget create_render_target(std::uint32_t width, std::uint32_t height) const {
        auto allocator = compute_device();
        return RenderTarget{allocator.create_texture2d<float4>(width, height)};
    }

    [[nodiscard]] DepthTarget create_depth_target(std::uint32_t width, std::uint32_t height) const {
        auto state = std::make_shared<DepthTargetState>();
        state->width = width;
        state->height = height;
        auto device = compute_device();
        if (!device.valid()) {
            throw std::logic_error{"invalid graphics device"};
        }
        state->storage =
            device.implementation()->create_texture({width, height, runes::rhi::TextureFormat::depth32float});
        return DepthTarget{std::move(state)};
    }

    template <DataType T> [[nodiscard]] Buffer<T> create_buffer(std::size_t count) const {
        auto allocator = compute_device();
        return allocator.create_buffer<T>(count);
    }

    template <DataType T> [[nodiscard]] std::expected<Buffer<T>, Error> create_buffer(std::span<const T> values) const {
        auto allocator = compute_device();
        return allocator.create_buffer<T>(values);
    }

    template <DataType T> [[nodiscard]] UniformValue<T> create_uniform(const T &value) const {
        auto allocator = compute_device();
        return allocator.create_uniform(value);
    }

    template <typename T = float4>
    [[nodiscard]] Texture2D<T> create_texture2d(std::uint32_t width, std::uint32_t height, std::uint32_t mip_count = 1) const {
        auto allocator = compute_device();
        return allocator.create_texture2d<T>(width, height, mip_count);
    }

    [[nodiscard]] Sampler create_sampler(SamplerDesc descriptor = {}) const {
        auto allocator = compute_device();
        return allocator.create_sampler(descriptor);
    }

    template <typename Vertex, typename VI, typename VO, typename VR, typename VD, typename FI, typename FO,
              typename FR, typename FD>
    [[nodiscard]] auto compile(const VertexShader<VI, VO, VR, VD> &vertex,
                               const FragmentShader<FI, FO, FR, FD> &fragment, VertexLayout layout,
                               PipelineDesc descriptor = {}, CompileOptions options = {}) const
        -> std::expected<RenderPipeline<Vertex, VR, FR>, Error> {
        if (options.diagnostics) *options.diagnostics = {};
        static_assert(detail::stage_link_compatible<VO, FI>::value, "vertex outputs do not satisfy fragment inputs");
        if (!_impl) {
            return std::unexpected(Error{.code = ErrorCode::backend_unavailable, .message = "invalid graphics device"});
        }
        if (vertex.build_error()) {
            return std::unexpected(*vertex.build_error());
        }
        if (fragment.build_error()) {
            return std::unexpected(*fragment.build_error());
        }
        if (layout.stride() != sizeof(Vertex)) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "vertex layout stride does not match Vertex"});
        }
        auto compiled = compile_entries(vertex.entry(), fragment.entry(), std::move(layout), descriptor, options);
        if (!compiled) {
            return std::unexpected(compiled.error());
        }
        return RenderPipeline<Vertex, VR, FR>{std::move(*compiled), vertex.captures(), fragment.captures()};
    }

    template <typename Vertex, typename Varyings, typename FragmentVaryings, typename VI, typename VO, typename VR,
              typename VF, typename FI, typename FO, typename FR, typename FF>
    [[nodiscard]] auto compile(
        const VertexShader<VI, VO, VR, detail::VertexDefinition<Vertex, Varyings, VF>> &vertex,
        const FragmentShader<FI, FO, FR, detail::FragmentDefinition<FragmentVaryings, FF>> &fragment,
        PipelineDesc descriptor = {}, CompileOptions options = {}) const {
        static_assert(std::same_as<Varyings, FragmentVaryings>,
                      "Structured raster stages must share the same varying record");
        return compile<Vertex>(vertex, fragment, vertex_layout<Vertex>(), descriptor, options);
    }

    [[nodiscard]] std::expected<Submission, Error> submit(RenderEncoder encoder) const;
    [[nodiscard]] std::expected<Submission, Error> submit(const Stream &stream, RenderEncoder encoder) const;
    [[nodiscard]] std::expected<void, Error> append(CommandEncoder &commands, RenderEncoder encoder) const;
};

[[nodiscard]] std::expected<Device, Error> create_device(const runes::Device &device);

} // namespace runes::graphics
