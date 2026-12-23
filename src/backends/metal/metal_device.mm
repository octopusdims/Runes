#include "metal_device.hpp"
#include "metal_stream.hpp"
#include <cstdio>
#include <cstdlib>
#include <runes/backends/metal.hpp>
#include <runes/runtime/rhi/compute_features.hpp>
#include <runes/runtime/rhi/cooperative_matmul.hpp>
#ifdef RUNES_BACKEND_RAYTRACING
#include "metal_ray_device.hpp"
#endif

#ifdef RUNES_BACKEND_GRAPHICS
#include <runes/graphics/device_interface.hpp>
namespace runes::metal::detail {
std::expected<std::shared_ptr<runes::rhi::DeviceExtension>, Error>
create_metal_raster_extension(const std::shared_ptr<runes::rhi::DeviceImpl> &);
}
#endif

namespace runes::metal::detail {
std::expected<std::shared_ptr<rhi::DeviceExtension>, Error>
create_cooperative_matmul_extension(const std::shared_ptr<rhi::DeviceImpl> &owner);

namespace {
ComputeFeatures compute_features(id<MTLDevice> device) {
    ComputeFeatures result;
    const auto native = [](bool value) {
        // Metal has no separate logical-device feature-enable mask. This says
        // the native API is available, not that generated Runes MSL uses it.
        return ComputeFeature{.known = true, .supported = value, .enabled = value};
    };
    const bool apple6 = [device supportsFamily:MTLGPUFamilyApple6];
    const bool mac2 = [device supportsFamily:MTLGPUFamilyMac2];
    auto &s = result.subgroup;
    s.size_is_pipeline_specific = true;
    s.basic = native(true);
    s.shuffle = s.shuffle_relative = native(apple6 || mac2);
    s.quad = native([device supportsFamily:MTLGPUFamilyApple4] || mac2);
    s.size_control = native(false);
    s.size_query = s.lane_id_query = s.basic;
    s.size_query.lowered = s.lane_id_query.lowered = true;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 110000
    if (@available(macOS 11.0, *)) {
        const bool apple7 = [device supportsFamily:MTLGPUFamilyApple7];
        s.arithmetic = native(apple7 || mac2);
        s.sum_f32 = s.arithmetic;
        s.sum_f32.lowered = s.sum_f32.enabled;
        result.cooperative_matrix.multiply_add = native(apple7);
        result.cooperative_matrix.compute_stage = apple7;
    }
#endif
    // The published Apple-family table establishes support starting at Apple7.
    // Other families remain unknown rather than claiming a hardware absence.
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 130000
    if (@available(macOS 13.0, *)) {
        if ([device supportsFamily:MTLGPUFamilyApple7]) {
            result.atomics.buffer_f32_add = native(true);
            result.atomics.buffer_f32_add.lowered = true;
        }
    }
#endif
    auto &p = result.precision;
    // MSL char/uchar, short/ushort and half are baseline scalar types. These
    // properties concern native language availability, not arithmetic speed.
    p.storage_buffer_16bit = p.uniform_buffer_16bit = native(true);
    p.storage_buffer_8bit = p.uniform_buffer_8bit = native(true);
    p.float16_arithmetic = p.int16_arithmetic = p.int8_arithmetic = native(true);
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
    if (@available(macOS 14.0, *)) p.bfloat16_type = native(apple6 || mac2);
#endif
    result.cooperative_matrix.native_api = "Metal SIMD-group matrix (no device mode enumeration)";
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        auto &tensor = result.cooperative_matrix.tensor_multiply_add;
        tensor = native([device supportsFamily:MTLGPUFamilyMetal4]);
        tensor.lowered = tensor.enabled;
        if (tensor.enabled)
            result.cooperative_matrix.native_api =
                "Metal 4 inline tensor and SIMD-group matrices (no device mode enumeration)";
    }
#endif
    result.query_notes =
        "Metal GPU-family query with Apple's feature tables; no shader is compiled by this query. "
        "SIMD width must be read from the actual MTLComputePipelineState.threadExecutionWidth. "
        "Matrix dimensions/types are not enumerated by MTLDevice, so modes remain unknown and empty. "
        "Unmapped operation/type combinations remain unknown; per-pipeline MSL version checks are still required. "
        "Named subgroup operations and buffer FP32 atomic-add have scalar-DSL lowerings. "
        "FP32 atomic-add requires macOS 13/MSL 3.0 and verified Apple7-family support; other families remain unknown.";
    return result;
}
} // namespace

// Programmatic Xcode capture is opt-in. Leave an existing Instruments or Xcode
// session alone, and never replace a previous capture on disk.
void MetalDevice::start_profile_capture() {
    const auto *path = std::getenv("RUNES_METAL_CAPTURE_PATH");
    if (!path || !*path || !kernel_profiling_enabled()) return;
    NSString *file = [NSString stringWithUTF8String:path];
    auto manager = [MTLCaptureManager sharedCaptureManager];
    if (!file.isAbsolutePath || [NSFileManager.defaultManager fileExistsAtPath:file] || manager.isCapturing ||
        ![manager supportsDestination:MTLCaptureDestinationGPUTraceDocument]) {
        std::fprintf(stderr, "Runes: Metal capture needs MTL_CAPTURE_ENABLED=1 and a new absolute .gputrace path\n");
        return;
    }
    auto descriptor = [[MTLCaptureDescriptor alloc] init];
    descriptor.captureObject = _device;
    descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
    descriptor.outputURL = [NSURL fileURLWithPath:file];
    NSError *error = nil;
    _owns_capture = [manager startCaptureWithDescriptor:descriptor error:&error];
    if (!_owns_capture)
        std::fprintf(stderr, "Runes: Metal capture failed: %s\n", error ? error.localizedDescription.UTF8String : "unknown error");
}

MetalDevice::~MetalDevice() {
    if (_owns_capture) {
        @autoreleasepool {
            [[MTLCaptureManager sharedCaptureManager] stopCapture];
        }
    }
}

std::string MetalDevice::name() const { return "Metal: " + from_ns(_device.name); }

bool MetalDevice::supports_ray_queries() const noexcept {
#ifdef RUNES_BACKEND_RAYTRACING
    if (@available(macOS 12.0, *)) {
        return _device.supportsRaytracing;
    }
#endif
    return false;
}

DeviceCapabilities MetalDevice::capabilities() const noexcept {
    auto sizes = _device.maxThreadsPerThreadgroup;
    const bool tables = _device.argumentBuffersSupport == MTLArgumentBuffersTier2;
    return {.max_threadgroup_size_x = static_cast<std::uint32_t>(sizes.width),
            .max_threadgroup_size_y = static_cast<std::uint32_t>(sizes.height),
            .max_threadgroup_size_z = static_cast<std::uint32_t>(sizes.depth),
            .max_threads_per_threadgroup = 1024,
            .max_shared_memory_bytes = _device.maxThreadgroupMemoryLength,
            .non_uniform_threadgroups =
                [_device supportsFamily:MTLGPUFamilyApple4] || [_device supportsFamily:MTLGPUFamilyMac2],
            .native_graphics = true,
            .presentation = true,
            .gpu_timing = true,
            .ray_tracing = supports_ray_queries(),
            .texture_tables = {tables, tables, tables ? 1'000'000u : 0u}};
}

std::expected<std::shared_ptr<rhi::StreamImpl>, Error> MetalDevice::create_stream() {
    @autoreleasepool {
        auto queue = [_device newCommandQueue];
        auto timeline = [_device newSharedEvent];
        if (queue == nil || timeline == nil) {
            return std::unexpected(
                Error{.code = ErrorCode::backend_unavailable, .message = "Metal stream/event creation failed"});
        }
        return std::make_shared<MetalStream>(device_id(), _device, queue, timeline);
    }
}

} // namespace runes::metal::detail

namespace runes::metal {
std::expected<Device, Error> create_device(DeviceOptions options) {
    using namespace detail;
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            return std::unexpected(
                Error{.code = ErrorCode::backend_unavailable, .message = "this system has no Metal device"});
        }
        auto impl = std::make_shared<MetalDevice>(device, std::move(options.shader_cache));
        impl->start_profile_capture();
        return Device{std::move(impl)};
    }
}
} // namespace runes::metal

namespace runes::metal::detail {

std::expected<std::shared_ptr<rhi::DeviceExtension>, Error> MetalDevice::extension(std::string_view name) {
    if (name == rhi::CooperativeMatmulDeviceImpl::extension_name)
        return create_cooperative_matmul_extension(shared_from_this());
    if (name == rhi::ComputeFeaturesExtension::extension_name) {
        return std::make_shared<rhi::ComputeFeaturesExtension>(compute_features(_device));
    }
#ifdef RUNES_BACKEND_RAYTRACING
    if (name == raytracing::RayTracingDeviceImpl::extension_name && supports_ray_queries()) {
        return create_metal_raytracing_extension(shared_from_this());
    }
#endif
#ifdef RUNES_BACKEND_GRAPHICS
    if (name == graphics::GraphicsDeviceImpl::extension_name) {
        return create_metal_raster_extension(shared_from_this());
    }
#endif
    return rhi::DeviceImpl::extension(name);
}

} // namespace runes::metal::detail
