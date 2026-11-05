#include "raytracing.hpp"
#include "embree.hpp"
#include <runes/runtime/rhi/device_interface.hpp>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace runes::cpu::internal {
namespace {
using AS = detail::AccelerationStructureState;
struct Mesh final : AS {
    std::unique_ptr<EmbreeScene> scene;
};
struct Acceleration final : AS {
    std::unique_ptr<EmbreeScene> scene;
};
Error invalid(std::string message) { return {.code = ErrorCode::invalid_binding, .message = std::move(message)}; }

bool valid_transform(const float4x4 &transform) {
    const auto &c = transform.columns;
    for (const auto &column : c)
        for (float value : column.data)
            if (!std::isfinite(value)) return false;
    if (c[0][3] != 0.f || c[1][3] != 0.f || c[2][3] != 0.f || c[3][3] != 1.f) return false;
    const double determinant = double(c[0][0]) * (double(c[1][1]) * c[2][2] - double(c[2][1]) * c[1][2]) -
                               double(c[1][0]) * (double(c[0][1]) * c[2][2] - double(c[2][1]) * c[0][2]) +
                               double(c[2][0]) * (double(c[0][1]) * c[1][2] - double(c[1][1]) * c[0][2]);
    return determinant != 0.;
}

class RayDevice final : public raytracing::detail::RayTracingDeviceImpl {
    std::shared_ptr<detail::DeviceImpl> device;
    std::shared_ptr<EmbreeDevice> embree;

  public:
    RayDevice(std::shared_ptr<detail::DeviceImpl> d, std::shared_ptr<EmbreeDevice> e)
        : device(std::move(d)), embree(std::move(e)) {}
    std::expected<std::shared_ptr<AS>, Error> create_mesh(const std::shared_ptr<detail::BufferState> &v,
                                                          const std::shared_ptr<detail::BufferState> &i) override {
        try {
            if (!v || !i || v->device_id != device->device_id() || i->device_id != device->device_id() ||
                v->usage != BufferUsage::acceleration_build_input ||
                i->usage != BufferUsage::acceleration_build_input || v->type != runes::type_of<float3>() ||
                i->type != runes::type_of<std::uint32_t>() || v->element_size != sizeof(float3) ||
                i->element_size != sizeof(std::uint32_t) || !v->count || !i->count || i->count % 3 ||
                v->count > UINT32_MAX || i->count / 3 >= RTC_INVALID_GEOMETRY_ID)
                return std::unexpected(
                    invalid("mesh requires device-owned nonempty float3 vertices and flat u32 build inputs"));
            auto vertices = detail::download_buffer(v, 0, v->size_bytes());
            auto indices = detail::download_buffer(i, 0, i->size_bytes());
            if (!vertices) return std::unexpected(vertices.error());
            if (!indices) return std::unexpected(indices.error());
            auto mesh = std::make_shared<Mesh>();
            mesh->owner = device;
            mesh->device_id = device->device_id();
            for (std::size_t n = 0; n < i->count; ++n) {
                std::uint32_t index;
                std::memcpy(&index, indices->data() + n * sizeof(index), sizeof(index));
                if (index >= v->count) return std::unexpected(invalid("triangle index is outside the vertex buffer"));
            }
            mesh->scene = std::make_unique<EmbreeScene>(embree);
            mesh->scene->build_mesh(*vertices, *indices);
            return mesh;
        } catch (const std::exception &e) {
            return std::unexpected(invalid(e.what()));
        }
    }
    std::expected<std::shared_ptr<AS>, Error> create_accel(std::span<const raytracing::Instance> input) override {
        try {
            if (input.empty() || input.size() >= RTC_INVALID_GEOMETRY_ID)
                return std::unexpected(invalid("instance count must be nonzero and within CPU limits"));
            auto accel = std::make_shared<Acceleration>();
            accel->kind = AS::Kind::instances;
            accel->owner = device;
            accel->device_id = device->device_id();
            accel->scene = std::make_unique<EmbreeScene>(embree);
            for (std::size_t id = 0; id < input.size(); ++id) {
                const auto &source = input[id];
                auto mesh = std::dynamic_pointer_cast<Mesh>(source.mesh.state());
                if (!mesh || mesh->device_id != device->device_id())
                    return std::unexpected(invalid("instance mesh must belong to the ray tracing device"));
                if (source.mask > 255u) return std::unexpected(invalid("instance mask must fit eight bits"));
                if (!valid_transform(source.object_to_world))
                    return std::unexpected(invalid("instance transform must be finite, affine and invertible"));
                accel->scene->add_instance(static_cast<std::uint32_t>(id), *mesh->scene, source.object_to_world,
                                           source.mask);
                accel->children.push_back(std::move(mesh));
            }
            accel->scene->commit();
            return accel;
        } catch (const std::exception &e) {
            return std::unexpected(invalid(e.what()));
        }
    }
};
} // namespace

void *acceleration_binding(detail::AccelerationStructureState &state) {
    auto *accel = dynamic_cast<Acceleration *>(&state);
    if (!accel) throw std::invalid_argument("resource is not a CPU query acceleration");
    return accel;
}
std::shared_ptr<detail::DeviceExtension> create_raytracing_extension(std::shared_ptr<detail::DeviceImpl> device,
                                                                     std::shared_ptr<EmbreeDevice> embree) {
    return std::make_shared<RayDevice>(std::move(device), std::move(embree));
}
void trace_ray(Invocation *call, unsigned binding, const float *ray, std::uint32_t mask, std::uint32_t any_hit,
               std::uint32_t *result) noexcept {
    static_cast<const Acceleration *>(call->buffers[binding])->scene->trace(ray, mask, any_hit != 0, result);
}
void trace_simd(Invocation *call, unsigned binding, const float *rays, const std::uint32_t *masks,
                std::uint32_t active, std::uint32_t any_hit, unsigned width, std::uint32_t *result) noexcept {
    static_cast<const Acceleration *>(call->buffers[binding])->scene->trace_simd(
        rays, masks, active, any_hit != 0, width, result);
}
} // namespace runes::cpu::internal
