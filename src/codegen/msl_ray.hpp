#pragma once

#include <string_view>
#include <string>

namespace runes::codegen::detail {

std::string msl_curve_intersection_helper();

inline constexpr std::string_view msl_accel_argument_type = R"msl(
#if defined(RUNES_GROUPED_RAY_QUERIES)
struct RunesAccelerationPart {
    instance_acceleration_structure scene [[id(0)]];
    const device uint *primitive_bases [[id(1)]];
};
using RunesAccelArgument = const device RunesAccelerationPart *;
#else
using RunesAccelArgument = instance_acceleration_structure;
#endif

)msl";

inline constexpr std::string_view msl_curve_candidate_helper = R"msl(
#if __METAL_VERSION__ >= 310
inline float4 runes_intersect_curve_data(const device float4 *data, float4 origin_tmin, float4 direction_tmax) {
    const bool ribbon = data[0].x != 0.f;
    const float4 p0=data[1], p1=data[2], p2=data[3], p3=data[4];
    float4 w0(0.f), w1(0.f), w2(0.f), w3(0.f);
    if (ribbon) {
        w0=data[5]; w1=data[6]; w2=data[7]; w3=data[8];
    }
    // The companion recovers round-curve exit hits omitted by native
    // traversal, including rays entering through an open curve endpoint.
    // Such a ray can start outside the entire curve's bounding box.
    return runes_intersect_curve(p0,p1,p2,p3,w0,w1,w2,w3,origin_tmin,direction_tmax,ribbon);
}
#endif

)msl";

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

inline constexpr std::string_view msl_trace_closest_helper = R"msl(inline RunesTraceResult runes_trace_closest_part(
    instance_acceleration_structure scene, float4 origin_tmin, float4 direction_tmax, uint mask,
    const device uint *primitive_bases = nullptr) {
    RunesTraceResult result{false, direction_tmax.w, 0xffffffffu, 0xffffffffu, float2(0.f)};
    ray value(origin_tmin.xyz, direction_tmax.xyz, origin_tmin.w, direction_tmax.w);
    intersection_params params;
    params.force_opacity(forced_opacity::opaque);
    params.set_triangle_cull_mode(triangle_cull_mode::none);
    params.accept_any_intersection(false);
#if __METAL_VERSION__ >= 310
    params.assume_geometry_type(geometry_type::triangle | geometry_type::curve | geometry_type::bounding_box);
    intersection_query<instancing, triangle_data, curve_data> query(value, scene, mask & 0xffu, params);
#else
    intersection_query<instancing, triangle_data> query(value, scene, mask & 0xffu, params);
#endif
    float2 procedural_parameters(0.f);
    while (query.next()) {
#if __METAL_VERSION__ >= 310
        if (query.get_candidate_intersection_type() == intersection_type::bounding_box) {
            const float maximum = query.get_committed_intersection_type() == intersection_type::none
                ? direction_tmax.w : query.get_committed_distance();
            const float4 candidate = runes_intersect_curve_data(
                (const device float4 *)query.get_candidate_primitive_data(),
                float4(query.get_candidate_ray_origin(),origin_tmin.w),
                float4(query.get_candidate_ray_direction(),maximum));
            if (candidate.w != 0.f) {
                query.commit_bounding_box_intersection(candidate.x);
                procedural_parameters = candidate.yz;
            }
        }
#endif
    }
    const auto kind = query.get_committed_intersection_type();
    result.hit = kind == intersection_type::triangle;
#if __METAL_VERSION__ >= 310
    result.hit = result.hit || kind == intersection_type::curve || kind == intersection_type::bounding_box;
#endif
    if (result.hit) {
        result.t = query.get_committed_distance();
        result.instance_index = query.get_committed_user_instance_id();
        result.primitive_index = query.get_committed_primitive_id();
        if (primitive_bases) result.primitive_index += primitive_bases[query.get_committed_instance_id()];
#if __METAL_VERSION__ >= 310
        result.barycentrics = kind == intersection_type::curve
            ? float2(query.get_committed_curve_parameter(), 0.f)
            : kind == intersection_type::bounding_box ? procedural_parameters
            : query.get_committed_triangle_barycentric_coord();
#else
        result.barycentrics = query.get_committed_triangle_barycentric_coord();
#endif
    }
    return result;
}

inline RunesTraceResult runes_trace_closest(
    RunesAccelArgument scene, uint group_count, float4 origin_tmin, float4 direction_tmax, uint mask) {
#if defined(RUNES_GROUPED_RAY_QUERIES)
    RunesTraceResult best{false, direction_tmax.w, 0xffffffffu, 0xffffffffu, float2(0.f)};
    for (uint group = 0; group < group_count; ++group) {
        const auto candidate = runes_trace_closest_part(scene[group].scene, origin_tmin,
            float4(direction_tmax.xyz, best.t), mask, scene[group].primitive_bases);
        if (candidate.hit) best = candidate;
    }
    return best;
#else
    return runes_trace_closest_part(scene, origin_tmin, direction_tmax, mask);
#endif
}

)msl";

inline constexpr std::string_view msl_trace_occluded_helper = R"msl(inline bool runes_trace_occluded_part(
    instance_acceleration_structure scene, float4 origin_tmin, float4 direction_tmax, uint mask) {
    ray value(origin_tmin.xyz, direction_tmax.xyz, origin_tmin.w, direction_tmax.w);
    intersection_params params;
    params.force_opacity(forced_opacity::opaque);
    params.set_triangle_cull_mode(triangle_cull_mode::none);
    params.accept_any_intersection(true);
#if __METAL_VERSION__ >= 310
    params.assume_geometry_type(geometry_type::triangle | geometry_type::curve | geometry_type::bounding_box);
    intersection_query<instancing, triangle_data, curve_data> query(value, scene, mask & 0xffu, params);
#else
    intersection_query<instancing, triangle_data> query(value, scene, mask & 0xffu, params);
#endif
    while (query.next()) {
#if __METAL_VERSION__ >= 310
        if (query.get_candidate_intersection_type() == intersection_type::bounding_box) {
            const float4 candidate = runes_intersect_curve_data(
                (const device float4 *)query.get_candidate_primitive_data(),
                float4(query.get_candidate_ray_origin(),origin_tmin.w),
                float4(query.get_candidate_ray_direction(),direction_tmax.w));
            if (candidate.w != 0.f) query.commit_bounding_box_intersection(candidate.x);
        }
#endif
    }
    const auto kind = query.get_committed_intersection_type();
#if __METAL_VERSION__ >= 310
    return kind == intersection_type::triangle || kind == intersection_type::curve || kind == intersection_type::bounding_box;
#else
    return kind == intersection_type::triangle;
#endif
}

inline bool runes_trace_occluded(
    RunesAccelArgument scene, uint group_count, float4 origin_tmin, float4 direction_tmax, uint mask) {
#if defined(RUNES_GROUPED_RAY_QUERIES)
    for (uint group = 0; group < group_count; ++group)
        if (runes_trace_occluded_part(scene[group].scene, origin_tmin, direction_tmax, mask)) return true;
    return false;
#else
    return runes_trace_occluded_part(scene, origin_tmin, direction_tmax, mask);
#endif
}

)msl";

} // namespace runes::codegen::detail
