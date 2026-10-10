#include "embree.hpp"
#include <bit>
#include <cstring>
#include <stdexcept>
#include <string>

namespace runes::cpu::internal {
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

EmbreeScene::EmbreeScene(std::shared_ptr<EmbreeDevice> device)
    : _device(std::move(device)), _handle(rtcNewScene(_device->handle()), rtcReleaseScene) {
    _device->check();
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
    if (any_hit) {
        rtcOccluded1(_handle.get(), &query.ray);
        result[0] = query.ray.tfar < 0.f;
    } else {
        rtcIntersect1(_handle.get(), &query);
        if (query.hit.geomID == RTC_INVALID_GEOMETRY_ID) return;
        result[0] = 1;
        result[1] = std::bit_cast<std::uint32_t>(query.ray.tfar);
        result[2] = query.hit.instID[0];
        result[3] = query.hit.primID;
        result[4] = std::bit_cast<std::uint32_t>(query.hit.u);
        result[5] = std::bit_cast<std::uint32_t>(query.hit.v);
    }
}
} // namespace runes::cpu::internal
