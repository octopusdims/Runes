#pragma once

#include <runes/runtime/rhi/stream_interface.hpp>

namespace runes::interpreter::internal {

[[nodiscard]] std::shared_ptr<detail::StreamImpl> create_stream(DeviceId device);

} // namespace runes::interpreter::internal
