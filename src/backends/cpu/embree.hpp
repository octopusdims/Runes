#pragma once

#include <embree4/rtcore.h>
#include <runes/math/types.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>

namespace runes::cpu::internal {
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
    bool _packet4{}, _packet8{}, _packet16{};

  public:
    explicit EmbreeScene(std::shared_ptr<EmbreeDevice>);
    void build_mesh(std::span<const std::byte> vertices, std::span<const std::byte> indices);
    void add_instance(std::uint32_t id, const EmbreeScene &mesh, const float4x4 &transform, std::uint32_t mask);
    void commit();
    void trace_simd(const float *, const std::uint32_t *, std::uint32_t active,
                    bool any_hit, unsigned width, std::uint32_t *) const noexcept;
    void trace(const float *ray, std::uint32_t mask, bool any_hit, std::uint32_t *result) const noexcept;
};
} // namespace runes::cpu::internal
