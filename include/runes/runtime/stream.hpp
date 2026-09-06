#pragma once

#include <runes/runtime/command_encoder.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
#include <runes/runtime/submission.hpp>

namespace runes {

class Stream {
    std::shared_ptr<detail::DeviceImpl> _device;
    std::shared_ptr<detail::StreamImpl> _impl;
    Stream(std::shared_ptr<detail::DeviceImpl> device, std::shared_ptr<detail::StreamImpl> impl)
        : _device{std::move(device)}, _impl{std::move(impl)} {}
    friend class Device;

  public:
    Stream() = default;
    [[nodiscard]] bool valid() const noexcept { return _device && _impl; }
    [[nodiscard]] DeviceId device_id() const noexcept { return _device ? _device->device_id() : 0; }
    [[nodiscard]] std::expected<Submission, Error> submit(CommandEncoder encoder) const;
    [[nodiscard]] std::expected<Event, Error> signal() const;
    [[nodiscard]] std::expected<Submission, Error> wait(const Event &event) const;
    [[nodiscard]] std::expected<void, Error> synchronize() const;
};

} // namespace runes
