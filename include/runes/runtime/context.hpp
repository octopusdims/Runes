#pragma once

#include <algorithm>
#include <functional>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <runes/runtime/device.hpp>

namespace runes {

// Explicit registration works with static libraries and keeps Runtime independent of backends.
class Context {
  public:
    using DeviceFactory = std::function<std::expected<Device, Error>()>;

  private:
    mutable std::mutex _mutex;
    std::unordered_map<std::string, DeviceFactory> _backends;

  public:
    [[nodiscard]] std::expected<void, Error> register_backend(std::string name, DeviceFactory factory) {
        if (name.empty() || !factory) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "backend registration requires a name and factory"});
        }
        std::scoped_lock lock{_mutex};
        if (!_backends.emplace(std::move(name), std::move(factory)).second) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "backend name is already registered"});
        }
        return {};
    }
    [[nodiscard]] std::expected<Device, Error> create_device(std::string_view name) const {
        DeviceFactory factory;
        {
            std::scoped_lock lock{_mutex};
            auto found = _backends.find(std::string{name});
            if (found == _backends.end()) {
                return std::unexpected(Error{.code = ErrorCode::backend_unavailable,
                                             .message = "backend is not registered: " + std::string{name}});
            }
            factory = found->second;
        }
        auto device = factory();
        if (device && !device->valid()) {
            return std::unexpected(Error{.code = ErrorCode::backend_unavailable,
                                         .message = "backend factory returned an invalid device"});
        }
        return device;
    }
    [[nodiscard]] std::vector<std::string> registered_backends() const {
        std::scoped_lock lock{_mutex};
        std::vector<std::string> names;
        for (const auto &[name, factory] : _backends) {
            names.push_back(name);
        }
        std::sort(names.begin(), names.end());
        return names;
    }
};

} // namespace runes
