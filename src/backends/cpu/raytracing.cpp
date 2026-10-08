#include "raytracing.hpp"
#include "bvh.hpp"
#include <runes/runtime/rhi/device_interface.hpp>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace runes::cpu::internal {
namespace {
using bvh::Vec;
using bvh::Bounds;
using AS = detail::AccelerationStructureState;
struct Triangle {
    std::array<Vec, 3> p;
};
struct Mesh final : AS {
    Bounds bounds;
    bvh::Tree tree;
    std::vector<Triangle> triangles;
};
struct InstanceData {
    const Mesh *mesh;
    std::array<std::array<float, 4>, 3> inverse;
    std::uint32_t mask;
};
struct Acceleration final : AS {
    bvh::Tree tree;
    std::vector<InstanceData> instances;
};
struct Hit {
    bool hit{};
    float t;
    std::uint32_t instance{UINT32_MAX}, primitive{UINT32_MAX};
    float u{}, v{};
};
Error invalid(std::string message) { return {.code = ErrorCode::invalid_binding, .message = std::move(message)}; }
Vec transform(const std::array<std::array<float, 4>, 3> &m, const Vec &p, bool point) {
    Vec result;
    for (unsigned a = 0; a < 3; ++a)
        result[a] = ((m[a][0] * p[0] + m[a][1] * p[1]) + m[a][2] * p[2]) + (point ? m[a][3] : 0.f);
    return result;
}
// Sheared edge functions share arithmetic on adjacent triangle edges. Zero
// edge functions use double products, avoiding cracks at vertices and edges.
bool intersect(const Triangle &triangle, const Vec &o, const Vec &d, float tmin, Hit &hit, std::uint32_t primitive) {
    unsigned z = 0;
    for (unsigned a = 1; a < 3; ++a)
        if (std::abs(d[a]) > std::abs(d[z])) z = a;
    if (d[z] == 0.f) return false;
    unsigned x = (z + 1) % 3, y = (x + 1) % 3;
    if (d[z] < 0.f) std::swap(x, y);
    const auto sx = d[x] / d[z], sy = d[y] / d[z], sz = 1.f / d[z];
    std::array<float, 3> px, py, pz;
    for (unsigned i = 0; i < 3; ++i) {
        const auto &p = triangle.p[i];
        const auto az = p[z] - o[z];
        px[i] = (p[x] - o[x]) - sx * az;
        py[i] = (p[y] - o[y]) - sy * az;
        pz[i] = az * sz;
    }
    double e0 = px[1] * py[2] - py[1] * px[2], e1 = px[2] * py[0] - py[2] * px[0], e2 = px[0] * py[1] - py[0] * px[1];
    if (e0 == 0. || e1 == 0. || e2 == 0.) {
        e0 = double(px[1]) * py[2] - double(py[1]) * px[2];
        e1 = double(px[2]) * py[0] - double(py[2]) * px[0];
        e2 = double(px[0]) * py[1] - double(py[0]) * px[1];
    }
    if ((e0 < 0. || e1 < 0. || e2 < 0.) && (e0 > 0. || e1 > 0. || e2 > 0.)) return false;
    const auto det = (e0 + e1) + e2;
    if (det == 0.) return false;
    const auto t = ((e0 * pz[0] + e1 * pz[1]) + e2 * pz[2]) / det;
    if (!(t >= tmin && t <= hit.t) || !std::isfinite(t)) return false;
    hit.hit = true;
    hit.t = static_cast<float>(t);
    hit.primitive = primitive;
    hit.u = static_cast<float>(e1 / det);
    hit.v = static_cast<float>(e2 / det);
    return true;
}
bool trace_mesh(const Mesh &mesh, const Vec &o, const Vec &d, float tmin, Hit &hit, bool any_hit) {
    return mesh.tree.traverse(o, d, tmin, hit.t, [&](std::uint32_t start, std::uint32_t count) {
        for (std::uint32_t i = start; i < start + count; ++i) {
            const auto primitive = mesh.tree.order[i];
            if (intersect(mesh.triangles[primitive], o, d, tmin, hit, primitive) && any_hit) return true;
        }
        return false;
    });
}
Hit trace(const Acceleration &accel, const float *ray, std::uint32_t mask, bool any_hit) {
    Hit hit{.t = ray[7]};
    const Vec o{ray[0], ray[1], ray[2]}, d{ray[4], ray[5], ray[6]};
    if (!(ray[3] >= 0.f && ray[7] >= ray[3]) || !std::isfinite(ray[3]) || std::isnan(ray[7])) return hit;
    for (unsigned a = 0; a < 3; ++a)
        if (!std::isfinite(o[a]) || !std::isfinite(d[a])) return hit;
    accel.tree.traverse(o, d, ray[3], hit.t, [&](std::uint32_t first, std::uint32_t count) {
        for (std::uint32_t i = first; i < first + count; ++i) {
            const auto id = accel.tree.order[i];
            const auto &instance = accel.instances[id];
            if (!(instance.mask & mask & 255u)) continue;
            Hit local{.t = hit.t};
            trace_mesh(*instance.mesh, transform(instance.inverse, o, true), transform(instance.inverse, d, false),
                       ray[3], local, any_hit);
            if (local.hit) {
                hit = local;
                hit.instance = id;
                if (any_hit) return true;
            }
        }
        return false;
    });
    return hit;
}

class RayDevice final : public raytracing::detail::RayTracingDeviceImpl {
    std::shared_ptr<detail::DeviceImpl> device;

  public:
    explicit RayDevice(std::shared_ptr<detail::DeviceImpl> d) : device(std::move(d)) {}
    std::expected<std::shared_ptr<AS>, Error> create_mesh(const std::shared_ptr<detail::BufferState> &v,
                                                          const std::shared_ptr<detail::BufferState> &i) override {
        try {
            if (!v || !i || v->device_id != device->device_id() || i->device_id != device->device_id() ||
                v->usage != BufferUsage::acceleration_build_input ||
                i->usage != BufferUsage::acceleration_build_input || v->type != ir::type_of<float3>() ||
                i->type != ir::type_of<std::uint32_t>() || v->element_size != sizeof(float3) ||
                i->element_size != sizeof(std::uint32_t) || !v->count || !i->count || i->count % 3 ||
                v->count > UINT32_MAX || i->count / 3 >= bvh::Tree::leaf)
                return std::unexpected(
                    invalid("mesh requires device-owned nonempty float3 vertices and flat u32 build inputs"));
            auto vertices = detail::download_buffer(v, 0, v->size_bytes());
            auto indices = detail::download_buffer(i, 0, i->size_bytes());
            if (!vertices) return std::unexpected(vertices.error());
            if (!indices) return std::unexpected(indices.error());
            auto mesh = std::make_shared<Mesh>();
            mesh->owner = device;
            mesh->device_id = device->device_id();
            std::vector<bvh::Item> items;
            for (std::size_t n = 0; n < i->count / 3; ++n) {
                Triangle triangle;
                Bounds bounds;
                for (unsigned j = 0; j < 3; ++j) {
                    std::uint32_t index;
                    std::memcpy(&index, indices->data() + (3 * n + j) * sizeof(index), sizeof(index));
                    if (index >= v->count)
                        return std::unexpected(invalid("triangle index is outside the vertex buffer"));
                    float3 value;
                    std::memcpy(&value, vertices->data() + index * sizeof(value), sizeof(value));
                    for (unsigned a = 0; a < 3; ++a) {
                        if (!std::isfinite(value[a])) return std::unexpected(invalid("triangle vertex must be finite"));
                        triangle.p[j][a] = value[a];
                    }
                    bounds.include(triangle.p[j]);
                }
                mesh->triangles.push_back(triangle);
                mesh->bounds.include(bounds);
                Vec center;
                for (unsigned a = 0; a < 3; ++a) center[a] = bounds.lo[a] * .5f + bounds.hi[a] * .5f;
                items.push_back({bounds, center, static_cast<std::uint32_t>(n)});
            }
            mesh->tree = bvh::Tree(std::move(items));
            return mesh;
        } catch (const std::exception &e) {
            return std::unexpected(invalid(e.what()));
        }
    }
    std::expected<std::shared_ptr<AS>, Error> create_accel(std::span<const raytracing::Instance> input) override {
        try {
            if (input.empty() || input.size() >= bvh::Tree::leaf)
                return std::unexpected(invalid("instance count must be nonzero and within CPU limits"));
            auto accel = std::make_shared<Acceleration>();
            accel->kind = AS::Kind::instances;
            accel->owner = device;
            accel->device_id = device->device_id();
            std::vector<bvh::Item> items;
            for (std::size_t id = 0; id < input.size(); ++id) {
                const auto &source = input[id];
                auto mesh = std::dynamic_pointer_cast<Mesh>(source.mesh.state());
                if (!mesh || mesh->device_id != device->device_id())
                    return std::unexpected(invalid("instance mesh must belong to the ray tracing device"));
                if (source.mask > 255u) return std::unexpected(invalid("instance mask must fit eight bits"));
                const auto &c = source.object_to_world.columns;
                for (const auto &column : c)
                    for (auto value : column.data)
                        if (!std::isfinite(value)) return std::unexpected(invalid("instance transform must be finite"));
                if (c[0][3] != 0.f || c[1][3] != 0.f || c[2][3] != 0.f || c[3][3] != 1.f)
                    return std::unexpected(invalid("instance transform must be affine"));
                std::array<std::array<double, 6>, 3> matrix{};
                for (unsigned r = 0; r < 3; ++r) {
                    for (unsigned a = 0; a < 3; ++a) matrix[r][a] = c[a][r];
                    matrix[r][r + 3] = 1.;
                }
                for (unsigned a = 0; a < 3; ++a) {
                    unsigned pivot = a;
                    for (unsigned r = a + 1; r < 3; ++r)
                        if (std::abs(matrix[r][a]) > std::abs(matrix[pivot][a])) pivot = r;
                    if (matrix[pivot][a] == 0.)
                        return std::unexpected(invalid("instance transform must be invertible"));
                    std::swap(matrix[a], matrix[pivot]);
                    const auto scale = matrix[a][a];
                    for (auto &value : matrix[a]) value /= scale;
                    for (unsigned r = 0; r < 3; ++r)
                        if (r != a) {
                            const auto factor = matrix[r][a];
                            for (unsigned j = 0; j < 6; ++j) matrix[r][j] -= factor * matrix[a][j];
                        }
                }
                InstanceData instance{mesh.get(), {}, source.mask};
                for (unsigned r = 0; r < 3; ++r) {
                    double translation = 0.;
                    for (unsigned a = 0; a < 3; ++a) {
                        instance.inverse[r][a] = static_cast<float>(matrix[r][a + 3]);
                        translation -= matrix[r][a + 3] * c[3][a];
                    }
                    instance.inverse[r][3] = static_cast<float>(translation);
                    for (auto value : instance.inverse[r])
                        if (!std::isfinite(value))
                            return std::unexpected(invalid("instance inverse is outside FP32 range"));
                }
                Bounds world;
                for (unsigned corner = 0; corner < 8; ++corner) {
                    Vec p;
                    for (unsigned a = 0; a < 3; ++a) {
                        double value = c[3][a];
                        for (unsigned j = 0; j < 3; ++j)
                            value += double(c[j][a]) * ((corner & (1u << j)) ? mesh->bounds.hi[j] : mesh->bounds.lo[j]);
                        p[a] = static_cast<float>(value);
                        if (!std::isfinite(p[a]))
                            return std::unexpected(invalid("transformed bounds are outside FP32 range"));
                    }
                    world.include(p);
                }
                Vec center;
                for (unsigned a = 0; a < 3; ++a) center[a] = world.lo[a] * .5f + world.hi[a] * .5f;
                items.push_back({world, center, static_cast<std::uint32_t>(id)});
                accel->instances.push_back(instance);
                accel->children.push_back(std::move(mesh));
            }
            accel->tree = bvh::Tree(std::move(items));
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
std::shared_ptr<detail::DeviceExtension> create_raytracing_extension(std::shared_ptr<detail::DeviceImpl> device) {
    return std::make_shared<RayDevice>(std::move(device));
}
void trace_ray(Invocation *call, unsigned binding, const float *ray, std::uint32_t mask, std::uint32_t any_hit,
               std::uint32_t *result) noexcept {
    const auto hit = trace(*static_cast<const Acceleration *>(call->buffers[binding]), ray, mask, any_hit != 0);
    result[0] = hit.hit;
    result[1] = std::bit_cast<std::uint32_t>(hit.t);
    result[2] = hit.instance;
    result[3] = hit.primitive;
    result[4] = std::bit_cast<std::uint32_t>(hit.u);
    result[5] = std::bit_cast<std::uint32_t>(hit.v);
}
} // namespace runes::cpu::internal
