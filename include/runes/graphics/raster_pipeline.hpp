#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <runes/graphics/buffer.hpp>
#include <runes/graphics/resource.hpp>

namespace runes::graphics {

class BoundDraw {
private:
    std::shared_ptr<detail::RenderPipelineImpl> _pipeline;
    std::shared_ptr<detail::VertexBufferState> _vertices;
    std::shared_ptr<detail::IndexBufferState> _indices;
    std::vector<runes::detail::ResourceBinding> _vertex_resources;
    std::vector<runes::detail::ResourceBinding> _fragment_resources;

    template<typename, typename, typename>
    friend class RenderPipeline;
    friend class RenderEncoder;

    BoundDraw(std::shared_ptr<detail::RenderPipelineImpl> pipeline,
              std::shared_ptr<detail::VertexBufferState> vertices,
              std::shared_ptr<detail::IndexBufferState> indices,
              std::vector<runes::detail::ResourceBinding> vertex_resources,
              std::vector<runes::detail::ResourceBinding> fragment_resources)
        : _pipeline{std::move(pipeline)},
          _vertices{std::move(vertices)},
          _indices{std::move(indices)},
          _vertex_resources{std::move(vertex_resources)},
          _fragment_resources{std::move(fragment_resources)} {}
};

template<typename Vertex, typename VertexResources, typename FragmentResources>
class RenderPipeline {
private:
    std::shared_ptr<detail::RenderPipelineImpl> _impl;
    explicit RenderPipeline(std::shared_ptr<detail::RenderPipelineImpl> impl)
        : _impl{std::move(impl)} {}
    friend class Device;

public:
    RenderPipeline() = default;

    template<GraphicsIndex Index>
    [[nodiscard]] BoundDraw bind(
        VertexBuffer<Vertex> &vertices, IndexBuffer<Index> &indices,
        ResourceSet<VertexResources> vertex_resources,
        ResourceSet<FragmentResources> fragment_resources) const {
        return BoundDraw{_impl, vertices._state, indices._state,
                         std::move(vertex_resources._bindings),
                         std::move(fragment_resources._bindings)};
    }

    template<GraphicsIndex Index>
        requires(VertexResources::size == 0u && FragmentResources::size == 0u)
    [[nodiscard]] BoundDraw bind(VertexBuffer<Vertex> &vertices,
                                 IndexBuffer<Index> &indices) const {
        return bind(vertices, indices, ResourceSet<VertexResources>{},
                    ResourceSet<FragmentResources>{});
    }

    [[nodiscard]] std::string_view generated_source() const noexcept {
        return _impl ? std::string_view{_impl->generated_source} : std::string_view{};
    }
};

} // namespace runes::graphics
