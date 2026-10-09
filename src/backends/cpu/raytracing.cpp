#include "raytracing.hpp"
#include "bvh.hpp"
#include <runes/runtime/rhi/device_interface.hpp>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace runes::cpu::internal {
namespace {
using bvh::Vec;
using bvh::Bounds;
using AS = detail::AccelerationStructureState;
struct Triangle {
    std::array<Vec, 3> p;
};
struct alignas(64) TrianglePacket {
    std::array<std::array<std::array<float, 4>, 3>, 3> p{};
    std::array<std::uint32_t, 4> ids{};
    unsigned count{};
    Triangle triangle(unsigned lane) const {
        Triangle result;
        for (unsigned v = 0; v < 3; ++v)
            for (unsigned a = 0; a < 3; ++a) result.p[v][a] = p[v][a][lane];
        return result;
    }
};
struct Mesh final : AS {
    Bounds bounds;
    bvh::Tree tree;
    std::vector<TrianglePacket> packets;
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
double near_origin_distance(const Triangle &triangle, const Vec &o, const Vec &d, double t, double depth) {
    if (std::abs(t) > 32. * std::numeric_limits<float>::epsilon() * depth) return t;
    // Shearing can erase a ray-origin offset when large projected depths
    // cancel. Re-evaluate the plane parameter before the interval test; an
    // offset by even one subnormal must not become a hit behind the origin.
    std::array<double, 3> a, b, normal;
    for (unsigned i = 0; i < 3; ++i) {
        a[i] = double(triangle.p[1][i]) - triangle.p[0][i];
        b[i] = double(triangle.p[2][i]) - triangle.p[0][i];
    }
    for (unsigned i = 0; i < 3; ++i) normal[i] = a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3];
    double numerator = 0., denominator = 0.;
    for (unsigned i = 0; i < 3; ++i) {
        numerator += normal[i] * (double(triangle.p[0][i]) - o[i]);
        denominator += normal[i] * d[i];
    }
    return numerator / denominator;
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
    const auto t = near_origin_distance(triangle, o, d, ((e0 * pz[0] + e1 * pz[1]) + e2 * pz[2]) / det,
                                        std::max({std::abs(pz[0]), std::abs(pz[1]), std::abs(pz[2])}));
    if (!(t >= tmin && t <= hit.t) || !std::isfinite(t)) return false;
    hit.hit = true;
    hit.t = static_cast<float>(t);
    hit.primitive = primitive;
    hit.u = static_cast<float>(e1 / det);
    hit.v = static_cast<float>(e2 / det);
    return true;
}
template <bool simd> bool trace_mesh(const Mesh &mesh, const Vec &o, const Vec &d, float tmin, Hit &hit, bool any_hit) {
    unsigned z = 0;
    for (unsigned a = 1; a < 3; ++a)
        if (std::abs(d[a]) > std::abs(d[z])) z = a;
    if (d[z] == 0.f) return false;
    unsigned x = (z + 1) % 3, y = (x + 1) % 3;
    if (d[z] < 0.f) std::swap(x, y);
    const auto sx = d[x] / d[z], sy = d[y] / d[z], sz = 1.f / d[z];
    return mesh.tree.traverse<simd>(o, d, tmin, hit.t, [&](std::uint32_t start, std::uint32_t count) {
        for (std::uint32_t i = start; i < start + count; ++i) {
            const auto &packet = mesh.packets[i];
#ifdef RUNES_CPU_BVH_SSE2
            if constexpr (simd) {
                __m128 px[3], py[3], pz[3];
                for (unsigned v = 0; v < 3; ++v) {
                    const auto az = _mm_sub_ps(_mm_loadu_ps(packet.p[v][z].data()), _mm_set1_ps(o[z]));
                    px[v] = _mm_sub_ps(_mm_sub_ps(_mm_loadu_ps(packet.p[v][x].data()), _mm_set1_ps(o[x])),
                                       _mm_mul_ps(_mm_set1_ps(sx), az));
                    py[v] = _mm_sub_ps(_mm_sub_ps(_mm_loadu_ps(packet.p[v][y].data()), _mm_set1_ps(o[y])),
                                       _mm_mul_ps(_mm_set1_ps(sy), az));
                    pz[v] = _mm_mul_ps(az, _mm_set1_ps(sz));
                }
                const auto e0 = _mm_sub_ps(_mm_mul_ps(px[1], py[2]), _mm_mul_ps(py[1], px[2]));
                const auto e1 = _mm_sub_ps(_mm_mul_ps(px[2], py[0]), _mm_mul_ps(py[2], px[0]));
                const auto e2 = _mm_sub_ps(_mm_mul_ps(px[0], py[1]), _mm_mul_ps(py[0], px[1]));
                const auto zero = _mm_setzero_ps();
                const auto negative =
                    _mm_or_ps(_mm_or_ps(_mm_cmplt_ps(e0, zero), _mm_cmplt_ps(e1, zero)), _mm_cmplt_ps(e2, zero));
                const auto positive =
                    _mm_or_ps(_mm_or_ps(_mm_cmpgt_ps(e0, zero), _mm_cmpgt_ps(e1, zero)), _mm_cmpgt_ps(e2, zero));
                auto candidates = static_cast<unsigned>(_mm_movemask_ps(
                    _mm_andnot_ps(_mm_and_ps(negative, positive), _mm_castsi128_ps(_mm_set1_epi32(-1)))));
                const auto boundary = static_cast<unsigned>(_mm_movemask_ps(
                    _mm_or_ps(_mm_or_ps(_mm_cmpeq_ps(e0, zero), _mm_cmpeq_ps(e1, zero)), _mm_cmpeq_ps(e2, zero))));
                // Recompute shared edges in double before rejecting a lane. A
                // rounded zero can hide the sign of the exact edge function.
                candidates |= boundary;
                candidates &= (1u << packet.count) - 1u;
                if (!candidates) continue;
                std::array<std::array<float, 4>, 3> edges, depths;
                _mm_storeu_ps(edges[0].data(), e0);
                _mm_storeu_ps(edges[1].data(), e1);
                _mm_storeu_ps(edges[2].data(), e2);
                for (unsigned v = 0; v < 3; ++v) _mm_storeu_ps(depths[v].data(), pz[v]);
                for (unsigned lane = 0; lane < packet.count; ++lane) {
                    if (!(candidates & (1u << lane))) continue;
                    if (boundary & (1u << lane)) {
                        if (intersect(packet.triangle(lane), o, d, tmin, hit, packet.ids[lane]) && any_hit) return true;
                        continue;
                    }
                    const double a = edges[0][lane], b = edges[1][lane], c = edges[2][lane];
                    const auto det = (a + b) + c;
                    if (det == 0.) continue;
                    auto t = ((a * depths[0][lane] + b * depths[1][lane]) + c * depths[2][lane]) / det;
                    const auto depth =
                        std::max({std::abs(depths[0][lane]), std::abs(depths[1][lane]), std::abs(depths[2][lane])});
                    if (std::abs(t) <= 32. * std::numeric_limits<float>::epsilon() * depth)
                        t = near_origin_distance(packet.triangle(lane), o, d, t, depth);
                    if (!(t >= tmin && t <= hit.t) || !std::isfinite(t)) continue;
                    hit.hit = true;
                    hit.t = static_cast<float>(t);
                    hit.primitive = packet.ids[lane];
                    hit.u = static_cast<float>(b / det);
                    hit.v = static_cast<float>(c / det);
                    if (any_hit) return true;
                }
                continue;
            }
#endif
            for (unsigned lane = 0; lane < packet.count; ++lane)
                if (intersect(packet.triangle(lane), o, d, tmin, hit, packet.ids[lane]) && any_hit) return true;
        }
        return false;
    });
}
template <bool simd> Hit trace(const Acceleration &accel, const float *ray, std::uint32_t mask, bool any_hit) {
    Hit hit{.t = ray[7]};
    const Vec o{ray[0], ray[1], ray[2]}, d{ray[4], ray[5], ray[6]};
    if (!(ray[3] >= 0.f && ray[7] >= ray[3]) || !std::isfinite(ray[3]) || std::isnan(ray[7])) return hit;
    for (unsigned a = 0; a < 3; ++a)
        if (!std::isfinite(o[a]) || !std::isfinite(d[a])) return hit;
    const auto visit_instance = [&](std::uint32_t id) {
        const auto &instance = accel.instances[id];
        if (!(instance.mask & mask & 255u)) return false;
        Hit local{.t = hit.t};
        trace_mesh<simd>(*instance.mesh, transform(instance.inverse, o, true), transform(instance.inverse, d, false),
                         ray[3], local, any_hit);
        if (local.hit) {
            hit = local;
            hit.instance = id;
            return any_hit;
        }
        return false;
    };
    // A singleton TLAS has no instance choice to prune. Its BLAS still applies
    // the full interval test after the same affine ray transformation.
    if (accel.instances.size() == 1) {
        visit_instance(0);
        return hit;
    }
    accel.tree.traverse<simd>(o, d, ray[3], hit.t, [&](std::uint32_t first, std::uint32_t count) {
        for (std::uint32_t i = first; i < first + count; ++i) {
            const auto id = accel.tree.order[i];
            if (visit_instance(id)) return true;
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
            std::vector<Triangle> triangles;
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
                triangles.push_back(triangle);
                mesh->bounds.include(bounds);
                Vec center;
                for (unsigned a = 0; a < 3; ++a) center[a] = bounds.lo[a] * .5f + bounds.hi[a] * .5f;
                items.push_back({bounds, center, static_cast<std::uint32_t>(n)});
            }
            mesh->tree = bvh::Tree(std::move(items));
            for (auto &node : mesh->tree.nodes)
                for (unsigned child = 0; child < 4; ++child) {
                    if (!(node.child[child] & bvh::Tree::leaf)) continue;
                    const auto first = node.child[child] & ~bvh::Tree::leaf, count = node.count[child];
                    node.child[child] = bvh::Tree::leaf | static_cast<std::uint32_t>(mesh->packets.size());
                    node.count[child] = (count + 3u) / 4u;
                    for (unsigned offset = 0; offset < count; offset += 4) {
                        TrianglePacket packet;
                        packet.count = std::min(4u, count - offset);
                        for (unsigned lane = 0; lane < packet.count; ++lane) {
                            const auto id = mesh->tree.order[first + offset + lane];
                            packet.ids[lane] = id;
                            for (unsigned v = 0; v < 3; ++v)
                                for (unsigned a = 0; a < 3; ++a) packet.p[v][a][lane] = triangles[id].p[v][a];
                        }
                        mesh->packets.push_back(packet);
                    }
                }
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
    const auto hit = trace<true>(*static_cast<const Acceleration *>(call->buffers[binding]), ray, mask, any_hit != 0);
    result[0] = hit.hit;
    result[1] = std::bit_cast<std::uint32_t>(hit.t);
    result[2] = hit.instance;
    result[3] = hit.primitive;
    result[4] = std::bit_cast<std::uint32_t>(hit.u);
    result[5] = std::bit_cast<std::uint32_t>(hit.v);
}
void trace_ray_reference(Invocation *call, unsigned binding, const float *ray, std::uint32_t mask,
                         std::uint32_t any_hit, std::uint32_t *result) noexcept {
    const auto hit = trace<false>(*static_cast<const Acceleration *>(call->buffers[binding]), ray, mask, any_hit != 0);
    result[0] = hit.hit;
    result[1] = std::bit_cast<std::uint32_t>(hit.t);
    result[2] = hit.instance;
    result[3] = hit.primitive;
    result[4] = std::bit_cast<std::uint32_t>(hit.u);
    result[5] = std::bit_cast<std::uint32_t>(hit.v);
}
} // namespace runes::cpu::internal
