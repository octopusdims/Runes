#pragma once

namespace runes::detail {

// Source-level optional device capabilities. Extensions may retain their device;
// devices must not keep an owning reference back to such an extension.
class DeviceExtension {
public:
    virtual ~DeviceExtension() = default;
};

} // namespace runes::detail
