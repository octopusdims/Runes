#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <vector>
#include <runes/error.hpp>
#include <runes/runtime/surface.hpp>

namespace runes::detail {

struct FrameExtent {
    std::uint32_t width{}, height{};
    bool operator==(const FrameExtent &) const = default;
};

// Owned, tightly packed, top-down RGBA8 in display space. The producer fills a
// reservation before handing it off; alpha is opaque. No borrowed texture data
// or native platform objects cross the worker/UI thread boundary.
struct PresentationFrame {
    FrameExtent extent;
    std::vector<std::uint8_t> pixels;
};

class PresentationTarget {
  public:
    virtual ~PresentationTarget() = default;
    // Configure and reserve run on the window thread. A null reservation means
    // hidden, minimized, closed or full; callers must keep pumping UI events.
    [[nodiscard]] virtual std::expected<void, Error> configure(SwapchainOptions) = 0;
    [[nodiscard]] virtual std::expected<std::shared_ptr<PresentationFrame>, Error> reserve(FrameExtent) = 0;
    // Thread-safe handoff. Success means the source texture can be reused, not
    // that the UI has painted. Closing cancels frames, including late handoffs.
    [[nodiscard]] virtual std::expected<void, Error> enqueue(std::shared_ptr<const PresentationFrame>) = 0;
    [[nodiscard]] virtual bool closed() const noexcept = 0;
};

} // namespace runes::detail
