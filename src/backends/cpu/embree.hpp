#pragma once

#include <embree4/rtcore.h>
#include <runes/math/types.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>

namespace runes::raytracing {
struct Instance;
}

namespace runes::cpu::detail {
struct RayPacketCapabilities {
    bool width4{true}, width8{true}, width16{true};
    [[nodiscard]] constexpr unsigned select(unsigned width) const noexcept {
        if (width >= 16 && width16) return 16;
        if (width >= 8 && width8) return 8;
        if (width >= 4 && width4) return 4;
        return 1;
    }
};

class EmbreeDevice {
    std::once_flag _init;
    std::unique_ptr<RTCDeviceTy, decltype(&rtcReleaseDevice)> _handle{nullptr, rtcReleaseDevice};
    friend class EmbreeScene;
    RTCDevice handle();

  public:
    void check() const;
};

class EmbreeScene {
    std::shared_ptr<EmbreeDevice> _device;
    std::unique_ptr<RTCSceneTy, decltype(&rtcReleaseScene)> _handle;
    RayPacketCapabilities _packets;

  public:
    explicit EmbreeScene(std::shared_ptr<EmbreeDevice>, RayPacketCapabilities limit = {});
    void build_mesh(std::span<const std::byte> vertices, std::span<const std::byte> indices);
    void build_bspline_curves(std::span<const float4> controls, std::span<const std::uint32_t> first_controls,
                              std::span<const float3> normals);
    void add_instance(std::uint32_t id, const EmbreeScene &mesh, const float4x4 &transform, std::uint32_t mask);
#ifdef RTC_GEOMETRY_INSTANCE_ARRAY
    void add_instances(std::uint32_t base_id, std::span<const raytracing::Instance> input,
                       std::span<EmbreeScene *const> prototypes, std::span<const std::uint32_t> indices);
#endif
    void commit();
    void trace_simd(const float *, const std::uint32_t *, std::uint32_t active,
                    bool any_hit, unsigned width, std::uint32_t *) const noexcept;
    void trace(const float *ray, std::uint32_t mask, bool any_hit, std::uint32_t *result) const noexcept;
};
} // namespace runes::cpu::detail
