#pragma once
#include <cstdint>
#include <memory>

namespace runes {
// Opaque lifetime only. Runtime owns resource state, validation and destruction.
class ResourceLifetime {
  public:
    virtual ~ResourceLifetime() = default;
};

class ResourceLease {
    std::shared_ptr<ResourceLifetime> _owner;
    std::uint64_t _device{};

  public:
    ResourceLease() = default;
    ResourceLease(std::shared_ptr<ResourceLifetime> owner, std::uint64_t device)
        : _owner{std::move(owner)}, _device{device} {}
    [[nodiscard]] explicit operator bool() const noexcept { return bool(_owner); }
    [[nodiscard]] const std::shared_ptr<ResourceLifetime> &owner() const noexcept { return _owner; }
    [[nodiscard]] std::uint64_t device_id() const noexcept { return _device; }
};
} // namespace runes
