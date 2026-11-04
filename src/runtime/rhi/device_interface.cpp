#include <runes/runtime/rhi/device_interface.hpp>

#include <algorithm>
#include <atomic>
#include <limits>
#include <optional>
#include <unordered_map>

namespace runes::detail {
namespace {
std::atomic<DeviceId> next_device_id{1};
}
DeviceImpl::DeviceImpl() : _id{next_device_id.fetch_add(1)} {}

std::expected<std::shared_ptr<StreamImpl>, Error> DeviceImpl::default_stream() {
    std::scoped_lock lock{_stream_mutex};
    if (!_default_stream) {
        auto result = create_stream();
        if (!result) {
            return result;
        }
        _default_stream = std::move(*result);
    }
    return _default_stream;
}

} // namespace runes::detail
