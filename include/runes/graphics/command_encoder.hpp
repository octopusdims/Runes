#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <utility>
#include <vector>

#include <runes/error.hpp>
#include <runes/graphics/raster_pipeline.hpp>
#include <runes/graphics/render_pass.hpp>
#include <runes/graphics/viewport.hpp>

namespace runes::graphics {

class RenderEncoder {
private:
  std::vector<RenderPassCommand> _passes;
  std::optional<RenderPassCommand> _active;
  std::vector<rhi::ResourceUsage> _active_usages;
  Viewport _viewport{};
  ScissorRect _scissor{};
  friend class Device;

public:
    RenderEncoder() = default;
    RenderEncoder(const RenderEncoder &) = delete;
    RenderEncoder &operator=(const RenderEncoder &) = delete;
    RenderEncoder(RenderEncoder &&other) noexcept { *this = std::move(other); }
    RenderEncoder &operator=(RenderEncoder &&other) noexcept {
        if (this != &other) {
            _passes = std::move(other._passes);
            _active = std::exchange(other._active, std::nullopt);
            _active_usages = std::move(other._active_usages);
            _viewport = other._viewport;
            _scissor = other._scissor;
        }
        return *this;
    }

    [[nodiscard]] std::expected<void, Error>
    begin_pass(RenderTarget &target, RenderPassDesc descriptor = {},
               DepthTarget *depth = nullptr);
    [[nodiscard]] std::expected<void, Error> set_viewport(Viewport viewport);
    [[nodiscard]] std::expected<void, Error> set_scissor(ScissorRect scissor);
    [[nodiscard]] std::expected<void, Error>
    draw_indexed(BoundDraw draw, std::uint32_t index_count,
                 std::uint32_t first_index = 0u,
                 std::uint32_t instance_count = 1u);
    [[nodiscard]] std::expected<void, Error> end_pass();
    [[nodiscard]] std::size_t dependency_count() const {
        runes::rhi::CommandList list;
        for (const auto &pass : _passes) list.usages.push_back(render_pass_resource_usages(pass));
        if (_active) list.usages.push_back(render_pass_resource_usages(*_active));
        runes::rhi::build_dependencies(list);
        return list.dependencies.size();
    }
};

} // namespace runes::graphics
