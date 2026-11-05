#pragma once

#include <runes/runtime/rhi/stream_interface.hpp>

namespace runes::interpreter::detail {

[[nodiscard]] std::shared_ptr<rhi::StreamImpl> create_stream(DeviceId device);

} // namespace runes::interpreter::detail
