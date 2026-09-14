#pragma once

#include <string_view>

namespace runes::codegen::detail {

// Only numeric snapshots leave these helpers. Native query objects cannot be
// copied, assigned, or returned, and stay outside the shared IR value system.
inline constexpr std::string_view msl_ray_result_type = R"msl(struct RunesTraceResult {
    bool hit;
    float t;
    uint instance_index;
    uint primitive_index;
    float2 barycentrics;
};

)msl";

inline constexpr std::string_view msl_trace_closest_helper = R"msl(inline RunesTraceResult runes_trace_closest(
    instance_acceleration_structure scene, float4 origin_tmin, float4 direction_tmax, uint mask) {
    RunesTraceResult result{false, direction_tmax.w, 0xffffffffu, 0xffffffffu, float2(0.f)};
    ray value(origin_tmin.xyz, direction_tmax.xyz, origin_tmin.w, direction_tmax.w);
    intersection_params params;
    params.force_opacity(forced_opacity::opaque);
    params.set_triangle_cull_mode(triangle_cull_mode::none);
    params.accept_any_intersection(false);
    intersection_query<instancing, triangle_data> query(value, scene, mask & 0xffu, params);
    while (query.next()) {}
    result.hit = query.get_committed_intersection_type() == intersection_type::triangle;
    if (result.hit) {
        result.t = query.get_committed_distance();
        result.instance_index = query.get_committed_instance_id();
        result.primitive_index = query.get_committed_primitive_id();
        result.barycentrics = query.get_committed_triangle_barycentric_coord();
    }
    return result;
}

)msl";

inline constexpr std::string_view msl_trace_occluded_helper = R"msl(inline bool runes_trace_occluded(
    instance_acceleration_structure scene, float4 origin_tmin, float4 direction_tmax, uint mask) {
    ray value(origin_tmin.xyz, direction_tmax.xyz, origin_tmin.w, direction_tmax.w);
    intersection_params params;
    params.force_opacity(forced_opacity::opaque);
    params.set_triangle_cull_mode(triangle_cull_mode::none);
    params.accept_any_intersection(true);
    intersection_query<instancing, triangle_data> query(value, scene, mask & 0xffu, params);
    while (query.next()) {}
    return query.get_committed_intersection_type() == intersection_type::triangle;
}

)msl";

} // namespace runes::codegen::detail
