#include "metal_device.hpp"
#include "metal_stream.hpp"
#include <runes/metal.hpp>

namespace runes::metal {

std::string MetalDevice::name() const { return "Metal: " + from_ns(_device.name); }

DeviceCapabilities MetalDevice::capabilities() const noexcept {
    auto sizes = _device.maxThreadsPerThreadgroup;
    return {.max_threadgroup_size_x = static_cast<std::uint32_t>(sizes.width),
            .max_threadgroup_size_y = static_cast<std::uint32_t>(sizes.height),
            .max_threadgroup_size_z = static_cast<std::uint32_t>(sizes.depth),
            .max_threads_per_threadgroup = 1024,
            .max_shared_memory_bytes = _device.maxThreadgroupMemoryLength,
            .non_uniform_threadgroups =
                [_device supportsFamily:MTLGPUFamilyApple4] || [_device supportsFamily:MTLGPUFamilyMac2],
            .native_graphics = true,
            .presentation = true,
            .gpu_timing = true};
}

std::expected<std::shared_ptr<detail::StreamImpl>, Error> MetalDevice::create_stream() {
    @autoreleasepool {
        auto queue = [_device newCommandQueue];
        auto timeline = [_device newSharedEvent];
        if (queue == nil || timeline == nil) {
            return std::unexpected(Error{.code = ErrorCode::backend_unavailable,
                                         .message = "Metal stream/event creation failed"});
        }
        return std::make_shared<MetalStream>(device_id(), _device, queue, timeline);
    }
}

std::expected<Device, Error> create_device() {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            return std::unexpected(
                Error{.code = ErrorCode::backend_unavailable, .message = "this system has no Metal device"});
        }
        return Device{std::make_shared<MetalDevice>(device)};
    }
}

} // namespace runes::metal
