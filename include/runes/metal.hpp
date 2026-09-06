#pragma once

#include <expected>

#include <runes/runtime.hpp>

namespace runes::metal {

[[nodiscard]] std::expected<Device, Error> create_device();

} // namespace runes::metal

