#pragma once

#include <runes/runtime.hpp>

namespace runes::examples::workloads {

// Captured uniforms keep their allocation identity while their contents can be
// updated per frame. The output stays explicit so resizing needs no recording.
[[nodiscard]] inline auto make_fractal_kernel(UniformValue<float4> camera,
                                              UniformValue<std::uint32_t> limit) {
    Callable<std::uint32_t(float, float, std::uint32_t)> escape_count =
        [](Float cx, Float cy, UInt maximum) -> UInt {
            Var x = 0.f, y = 0.f, xx = 0.f, yy = 0.f;
            Var count = 0u;
            while_([&] { return all(count < maximum, xx + yy <= 4.f); }, [&] {
                const auto next_y = 2.f * x * y + cy;
                x = xx - yy + cx;
                y = next_y;
                xx = x * x;
                yy = y * y;
                count += 1u;
            });
            return count;
        };
    Callable<float4(std::uint32_t, std::uint32_t, float)> palette =
        [](UInt count, UInt maximum, Float phase) -> Float4 {
            Var color = float4{0.005f, 0.008f, 0.018f, 1.f};
            if_(count != maximum, [&] {
                Var t = cast<float>(count % 64u) / 64.f + phase;
                if_(t >= 1.f, [&] { t -= 1.f; });
                const auto s = 1.f - t;
                color = dsl::make_float4(9.f * s * t * t * t, 15.f * s * s * t * t,
                                         8.5f * s * s * s * t, 1.f);
            });
            return color;
        };
    return Kernel2D{[camera, limit, escape_count, palette](TextureWrite<float4> image) {
        set_block_size(16, 8);
        const auto id = dispatch_id();
        const auto size = dispatch_size();
        const auto view = camera->value();
        const auto maximum = limit->value();
        const auto cx = (cast<float>(id.x) + .5f - cast<float>(size.x) * .5f) * view.z + view.x;
        const auto cy = (cast<float>(id.y) + .5f - cast<float>(size.y) * .5f) * view.z + view.y;
        const auto count = escape_count(cx, cy, maximum);
        image.write(id.xy(), palette(count, maximum, view.w));
    }};
}

inline constexpr std::uint32_t reduction_group_size = 64u;

// One full 64-lane group writes one partial sum. Dispatch ceil(input.size()/64)
// full groups: tail lanes contribute zero but still reach every barrier.
[[nodiscard]] inline auto make_reduction_kernel(Buffer<std::uint32_t> input) {
    Callable<std::uint32_t(std::uint32_t)> load_or_zero = [input](UInt index) -> UInt {
        Var value = 0u;
        if_(index < input->size(), [&] { value = input->read(index); });
        return value;
    };
    return Kernel1D{[load_or_zero](BufferWrite<std::uint32_t> partials) {
        set_block_size(reduction_group_size);
        const auto lane = thread_id().x;
        ThreadgroupArray<std::uint32_t, reduction_group_size> staged;
        staged.write(lane, load_or_zero(dispatch_id().x));
        threadgroup_barrier();
        // Only lane zero reads the complete shared group after the one
        // top-level barrier. Tail lanes contributed zero before synchronizing.
        if_(lane == 0u, [&] {
            Var sum = 0u;
            for_(reduction_group_size, [&](UInt index) { sum += staged.read(index); });
            partials.write(threadgroup_id().x, sum);
        });
    }};
}

} // namespace runes::examples::workloads
