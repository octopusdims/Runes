#pragma once

#include <volk.h>
#include <mutex>

namespace runes::vulkan::detail {
inline std::mutex &loader_mutex() {
    static std::mutex mutex;
    return mutex;
}

inline void load_device_table(VolkDeviceTable &table, VkDevice device,
                              PFN_vkGetDeviceProcAddr get_device_proc) {
    // Volk's instance-table loader writes the global vkGetDeviceProcAddr, and
    // its device-table loader reads that global for every entry. Serialize both
    // operations and use this device's instance dispatcher, even if a different
    // instance was loaded in between. The resulting table is independent.
    std::scoped_lock lock{loader_mutex()};
    const auto previous = ::vkGetDeviceProcAddr;
    ::vkGetDeviceProcAddr = get_device_proc;
    volkLoadDeviceTable(&table, device);
    ::vkGetDeviceProcAddr = previous;
}
} // namespace runes::vulkan::detail
