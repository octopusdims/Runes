#include "runtime/preparation_cache.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <optional>
#include <unordered_map>

namespace runes::rhi {
namespace {
std::atomic<DeviceId> next_device_id{1};
}
DeviceImpl::DeviceImpl() : _preparations{std::make_unique<PreparationCache>()}, _id{next_device_id.fetch_add(1)} {}
DeviceImpl::~DeviceImpl() = default;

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

} // namespace runes::rhi
