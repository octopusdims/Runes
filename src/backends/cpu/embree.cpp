#include "embree.hpp"
#include <runes/raytracing/accel.hpp>
#include <bit>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace runes::cpu::detail {
namespace {
using Geometry = std::unique_ptr<RTCGeometryTy, decltype(&rtcReleaseGeometry)>;
} // namespace

RTCDevice EmbreeDevice::handle() {
    std::call_once(_init, [&] {
        _handle.reset(rtcNewDevice(nullptr));
        check();
    });
    return _handle.get();
}

void EmbreeDevice::check() const {
    if (const auto error = rtcGetDeviceError(_handle.get()); error != RTC_ERROR_NONE)
        throw std::runtime_error("Embree error " + std::to_string(static_cast<unsigned>(error)));
}

EmbreeScene::EmbreeScene(std::shared_ptr<EmbreeDevice> device, RayPacketCapabilities limit)
    : _device(std::move(device)), _handle(rtcNewScene(_device->handle()), rtcReleaseScene) {
    _device->check();
    _packets.width4 = limit.width4 && rtcGetDeviceProperty(_device->handle(), RTC_DEVICE_PROPERTY_NATIVE_RAY4_SUPPORTED) != 0;
    _packets.width8 = limit.width8 && rtcGetDeviceProperty(_device->handle(), RTC_DEVICE_PROPERTY_NATIVE_RAY8_SUPPORTED) != 0;
    _packets.width16 = limit.width16 && rtcGetDeviceProperty(_device->handle(), RTC_DEVICE_PROPERTY_NATIVE_RAY16_SUPPORTED) != 0;
    rtcSetSceneFlags(_handle.get(), RTC_SCENE_FLAG_ROBUST);
    rtcSetSceneBuildQuality(_handle.get(), RTC_BUILD_QUALITY_HIGH);
    _device->check();
}

void EmbreeScene::build_mesh(std::span<const std::byte> vertices, std::span<const std::byte> indices) {
    Geometry geometry{rtcNewGeometry(_device->_handle.get(), RTC_GEOMETRY_TYPE_TRIANGLE), rtcReleaseGeometry};
    _device->check();
    auto *v = rtcSetNewGeometryBuffer(geometry.get(), RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, sizeof(float3),
                                      vertices.size() / sizeof(float3));
    auto *i = rtcSetNewGeometryBuffer(geometry.get(), RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
                                      3 * sizeof(std::uint32_t), indices.size() / (3 * sizeof(std::uint32_t)));
    _device->check();
    // The public build inputs can be modified or released after creation.
    std::memcpy(v, vertices.data(), vertices.size());
    std::memcpy(i, indices.data(), indices.size());
    rtcSetGeometryMask(geometry.get(), 255u);
    rtcSetGeometryBuildQuality(geometry.get(), RTC_BUILD_QUALITY_HIGH);
    rtcCommitGeometry(geometry.get());
    rtcAttachGeometryByID(_handle.get(), geometry.get(), 0);
    _device->check();
    commit();
}

void EmbreeScene::build_bspline_curves(std::span<const float4> controls,
                                      std::span<const std::uint32_t> first_controls,
                                      std::span<const float3> normals) {
    const auto type = normals.empty() ? RTC_GEOMETRY_TYPE_ROUND_BSPLINE_CURVE
                                      : RTC_GEOMETRY_TYPE_NORMAL_ORIENTED_BSPLINE_CURVE;
    Geometry geometry{rtcNewGeometry(_device->_handle.get(), type), rtcReleaseGeometry};
    _device->check();
    auto *vertices = rtcSetNewGeometryBuffer(geometry.get(), RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT4,
                                              sizeof(float4), controls.size());
    auto *indices = rtcSetNewGeometryBuffer(geometry.get(), RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT,
                                             sizeof(std::uint32_t), first_controls.size());
    _device->check();
    std::memcpy(vertices, controls.data(), controls.size_bytes());
    std::memcpy(indices, first_controls.data(), first_controls.size_bytes());
    if (!normals.empty()) {
        auto *buffer = rtcSetNewGeometryBuffer(geometry.get(), RTC_BUFFER_TYPE_NORMAL, 0, RTC_FORMAT_FLOAT3,
                                               sizeof(float3), normals.size());
        _device->check();
        std::memcpy(buffer, normals.data(), normals.size_bytes());
    }
    rtcSetGeometryMask(geometry.get(), 255u);
    rtcSetGeometryBuildQuality(geometry.get(), RTC_BUILD_QUALITY_HIGH);
    rtcCommitGeometry(geometry.get());
    rtcAttachGeometryByID(_handle.get(), geometry.get(), 0);
    _device->check();
    commit();
}

void EmbreeScene::add_instance(std::uint32_t id, const EmbreeScene &mesh, const float4x4 &transform,
                               std::uint32_t mask) {
    Geometry geometry{rtcNewGeometry(_device->_handle.get(), RTC_GEOMETRY_TYPE_INSTANCE), rtcReleaseGeometry};
    _device->check();
    rtcSetGeometryInstancedScene(geometry.get(), mesh._handle.get());
    rtcSetGeometryTransform(geometry.get(), 0, RTC_FORMAT_FLOAT4X4_COLUMN_MAJOR, transform.columns.data());
    rtcSetGeometryMask(geometry.get(), mask);
    rtcCommitGeometry(geometry.get());
    rtcAttachGeometryByID(_handle.get(), geometry.get(), id);
    _device->check();
}

#ifdef RTC_GEOMETRY_INSTANCE_ARRAY
void EmbreeScene::add_instances(std::uint32_t base_id, std::span<const raytracing::Instance> input,
                                std::span<EmbreeScene *const> prototypes, std::span<const std::uint32_t> indices) {
    Geometry geometry{rtcNewGeometry(_device->_handle.get(), RTC_GEOMETRY_TYPE_INSTANCE_ARRAY), rtcReleaseGeometry};
    _device->check();
    if (prototypes.size() == 1) {
        rtcSetGeometryInstancedScene(geometry.get(), prototypes.front()->_handle.get());
    } else {
        std::vector<RTCScene> scenes;
        scenes.reserve(prototypes.size());
        for (const auto *prototype : prototypes) scenes.push_back(prototype->_handle.get());
        rtcSetGeometryInstancedScenes(geometry.get(), scenes.data(), scenes.size());
        auto *buffer = rtcSetNewGeometryBuffer(geometry.get(), RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT,
                                               sizeof(std::uint32_t), input.size());
        _device->check();
        std::memcpy(buffer, indices.data(), indices.size_bytes());
    }
    constexpr auto stride = 12 * sizeof(float);
    auto *transforms = static_cast<float *>(rtcSetNewGeometryBuffer(
        geometry.get(), RTC_BUFFER_TYPE_TRANSFORM, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, stride, input.size()));
    _device->check();
    for (const auto &instance : input)
        for (unsigned row = 0; row < 3; ++row)
            for (unsigned column = 0; column < 4; ++column)
                *transforms++ = instance.object_to_world.columns[column][row];
    rtcSetGeometryMask(geometry.get(), input.front().mask);
    rtcCommitGeometry(geometry.get());
    rtcAttachGeometryByID(_handle.get(), geometry.get(), base_id);
    _device->check();
}
#endif

void EmbreeScene::commit() {
    rtcCommitScene(_handle.get());
    _device->check();
}

void EmbreeScene::trace(const float *ray, std::uint32_t mask, bool any_hit, std::uint32_t *result) const noexcept {
    result[0] = 0;
    result[1] = std::bit_cast<std::uint32_t>(ray[7]);
    result[2] = result[3] = UINT32_MAX;
    result[4] = result[5] = 0;
    RTCRayHit query{};
    query.ray.org_x = ray[0];
    query.ray.org_y = ray[1];
    query.ray.org_z = ray[2];
    query.ray.dir_x = ray[4];
    query.ray.dir_y = ray[5];
    query.ray.dir_z = ray[6];
    query.ray.tnear = ray[3];
    query.ray.tfar = ray[7];
    query.ray.mask = mask & 255u;
    query.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    for (auto &id : query.hit.instID) id = RTC_INVALID_GEOMETRY_ID;
#ifdef RTC_GEOMETRY_INSTANCE_ARRAY
    for (auto &id : query.hit.instPrimID) id = RTC_INVALID_GEOMETRY_ID;
#endif
    if (any_hit) {
        rtcOccluded1(_handle.get(), &query.ray);
        result[0] = query.ray.tfar < 0.f;
    } else {
        rtcIntersect1(_handle.get(), &query);
        if (query.hit.geomID == RTC_INVALID_GEOMETRY_ID) return;
        result[0] = 1;
        result[1] = std::bit_cast<std::uint32_t>(query.ray.tfar);
        result[2] = query.hit.instID[0];
#ifdef RTC_GEOMETRY_INSTANCE_ARRAY
        if (query.hit.instPrimID[0] != RTC_INVALID_GEOMETRY_ID) result[2] += query.hit.instPrimID[0];
#endif
        result[3] = query.hit.primID;
        result[4] = std::bit_cast<std::uint32_t>(query.hit.u);
        result[5] = std::bit_cast<std::uint32_t>(query.hit.v);
    }
}
namespace {
template <unsigned N, class Packet, class Intersect, class Occluded>
void trace_packet(RTCScene scene, const float *rays, const std::uint32_t *masks,
                  std::uint32_t active, bool any_hit, unsigned stride, std::uint32_t *result,
                  Intersect intersect, Occluded occluded) noexcept {
    alignas(64) int valid[N];
    alignas(64) Packet packet{};
    std::memcpy(packet.ray.org_x, rays, N * sizeof(float));
    std::memcpy(packet.ray.org_y, rays + 1 * stride, N * sizeof(float));
    std::memcpy(packet.ray.org_z, rays + 2 * stride, N * sizeof(float));
    std::memcpy(packet.ray.tnear, rays + 3 * stride, N * sizeof(float));
    std::memcpy(packet.ray.dir_x, rays + 4 * stride, N * sizeof(float));
    std::memcpy(packet.ray.dir_y, rays + 5 * stride, N * sizeof(float));
    std::memcpy(packet.ray.dir_z, rays + 6 * stride, N * sizeof(float));
    std::memcpy(packet.ray.tfar, rays + 7 * stride, N * sizeof(float));
    for (unsigned lane = 0; lane < N; ++lane) {
        valid[lane] = (active & (1u << lane)) ? -1 : 0;
        packet.ray.mask[lane] = masks[lane] & 255u;
        packet.hit.geomID[lane] = RTC_INVALID_GEOMETRY_ID;
        for (auto &ids : packet.hit.instID) ids[lane] = RTC_INVALID_GEOMETRY_ID;
#ifdef RTC_GEOMETRY_INSTANCE_ARRAY
        for (auto &ids : packet.hit.instPrimID) ids[lane] = RTC_INVALID_GEOMETRY_ID;
#endif
    }
    if (any_hit)
        occluded(valid, scene, &packet.ray, nullptr);
    else
        intersect(valid, scene, &packet, nullptr);
    for (unsigned lane = 0; lane < N; ++lane) {
        if (!valid[lane]) continue;
        result[1 * stride + lane] = std::bit_cast<std::uint32_t>(rays[7 * stride + lane]);
        result[2 * stride + lane] = result[3 * stride + lane] = UINT32_MAX;
        if (any_hit) {
            result[lane] = packet.ray.tfar[lane] < 0.f;
        } else if (packet.hit.geomID[lane] != RTC_INVALID_GEOMETRY_ID) {
            result[lane] = 1;
            result[1 * stride + lane] = std::bit_cast<std::uint32_t>(packet.ray.tfar[lane]);
            result[2 * stride + lane] = packet.hit.instID[0][lane];
#ifdef RTC_GEOMETRY_INSTANCE_ARRAY
            if (packet.hit.instPrimID[0][lane] != RTC_INVALID_GEOMETRY_ID)
                result[2 * stride + lane] += packet.hit.instPrimID[0][lane];
#endif
            result[3 * stride + lane] = packet.hit.primID[lane];
            result[4 * stride + lane] = std::bit_cast<std::uint32_t>(packet.hit.u[lane]);
            result[5 * stride + lane] = std::bit_cast<std::uint32_t>(packet.hit.v[lane]);
        }
    }
}
} // namespace
void EmbreeScene::trace_simd(const float *rays, const std::uint32_t *masks, std::uint32_t active,
                             bool any_hit, unsigned width, std::uint32_t *result) const noexcept {
    std::fill_n(result, 6 * width, 0u);
    if (!active) return;
    const auto packet_width = _packets.select(width);
    if (packet_width > 1) {
        for (unsigned offset = 0; offset < width; offset += packet_width) {
            const auto mask = (active >> offset) & ((1u << packet_width) - 1u);
            if (!mask) continue;
            if (packet_width == 16)
                trace_packet<16, RTCRayHit16>(_handle.get(), rays + offset, masks + offset, mask, any_hit,
                                             width, result + offset, rtcIntersect16, rtcOccluded16);
            else if (packet_width == 8)
                trace_packet<8, RTCRayHit8>(_handle.get(), rays + offset, masks + offset, mask, any_hit,
                                           width, result + offset, rtcIntersect8, rtcOccluded8);
            else
                trace_packet<4, RTCRayHit4>(_handle.get(), rays + offset, masks + offset, mask, any_hit,
                                           width, result + offset, rtcIntersect4, rtcOccluded4);
        }
        return;
    }
    for (unsigned lane = 0; lane < width; ++lane) {
        if (!(active & (1u << lane))) continue;
        float ray[8];
        std::uint32_t hit[6];
        for (unsigned c = 0; c < 8; ++c) ray[c] = rays[c * width + lane];
        trace(ray, masks[lane], any_hit, hit);
        for (unsigned c = 0; c < 6; ++c) result[c * width + lane] = hit[c];
    }
}
} // namespace runes::cpu::detail
