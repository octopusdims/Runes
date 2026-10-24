#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <unordered_map>
#include <utility>
#include <vector>

#include <runes/error.hpp>
#include <runes/graphics/raster_pipeline.hpp>
#include <runes/graphics/render_pass.hpp>
#include <runes/graphics/viewport.hpp>

namespace runes::graphics {

class RenderEncoder {
private:
    std::vector<detail::DrawCommand> _commands;
    RenderTarget *_target{nullptr};
    DepthTarget *_depth{nullptr};
    RenderPassDesc _pass{};
    Viewport _viewport{};
    ScissorRect _scissor{};
    bool _first_in_pass{true};
    bool _finished{false};
    friend class Device;

public:
    RenderEncoder() = default;
    RenderEncoder(const RenderEncoder &) = delete;
    RenderEncoder &operator=(const RenderEncoder &) = delete;
    RenderEncoder(RenderEncoder &&) noexcept = default;
    RenderEncoder &operator=(RenderEncoder &&) noexcept = default;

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
        runes::detail::CommandList list;
        for (const auto &command : _commands) list.usages.push_back(detail::draw_resource_usages(command));
        runes::detail::build_dependencies(list);
        return list.dependencies.size();
    }
};

} // namespace runes::graphics
