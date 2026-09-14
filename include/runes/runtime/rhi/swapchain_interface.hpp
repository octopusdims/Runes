#pragma once

#include <runes/runtime/rhi/command.hpp>
#include <runes/presentation/surface.hpp>

namespace runes::detail {

struct SwapchainImpl : ResourceState {
    SwapchainOptions options;
    [[nodiscard]] virtual std::expected<void, Error> configure(SwapchainOptions options) = 0;
    // Null success means no drawable is available; recording must not block indefinitely.
    // The command owns the acquired drawable and all native state until completion.
    [[nodiscard]] virtual std::expected<std::shared_ptr<ExtensionCommand>, Error>
    prepare_present(std::shared_ptr<TextureState> image) = 0;
};

} // namespace runes::detail
