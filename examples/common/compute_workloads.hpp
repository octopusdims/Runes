#pragma once

#include <runes/runtime.hpp>

namespace runes::examples::workloads {

// Captured uniforms keep their allocation identity while their contents can be
// updated per frame. The output stays explicit so resizing needs no recording.
[[nodiscard]] inline auto make_fractal_kernel(UniformValue<float4> camera,
                                              UniformValue<std::uint32_t> limit) {
    Callable<std::uint32_t(float, float, std::uint32_t)> escape_count =
        [](Float cx, Float cy, UInt maximum) {
            Var<float> x = 0.f, y = 0.f, xx = 0.f, yy = 0.f;
            Var<std::uint32_t> count = 0u;
            while_([&] { return (count.load() < maximum) & (xx.load() + yy.load() <= 4.f); }, [&] {
                const auto next_y = 2.f * x.load() * y.load() + cy;
                x.store(xx.load() - yy.load() + cx);
                y.store(next_y);
                xx.store(x.load() * x.load());
                yy.store(y.load() * y.load());
                count.store(count.load() + (1u));
            });
            return count.load();
        };
    Callable<float4(std::uint32_t, std::uint32_t, float)> palette =
        [](UInt count, UInt maximum, Float phase) {
            Var<runes::float4> color = float4{0.005f, 0.008f, 0.018f, 1.f};
            if_(count != maximum, [&] {
                Var<float> t = cast<float>(count % 64u) / 64.f + phase;
                if_(t.load() >= 1.f, [&] { t.store(t.load() - (1.f)); });
                Float s = 1.f - t.load();
                color.store(dsl::make_float4(9.f * s * t.load() * t.load() * t.load(), 15.f * s * s * t.load() * t.load(),
                                          8.5f * s * s * s * t.load(), 1.f));
            });
            return color.load();
        };
    return Kernel2D{[camera, limit, escape_count, palette](TextureWrite<float4> image) {
        set_block_size(16, 8);
        const auto id = dispatch_id();
        const auto size = dispatch_size();
        const auto view = camera->value();
        const auto maximum = limit->value();
        const auto cx = (cast<float>(id.x) + .5f - cast<float>(size.x) * .5f) * dsl::extract<2>(view) +
                        dsl::extract<0>(view);
        const auto cy = (cast<float>(id.y) + .5f - cast<float>(size.y) * .5f) * dsl::extract<2>(view) +
                        dsl::extract<1>(view);
        const auto count = escape_count(cx, cy, maximum);
        image.write(dsl::make_uint2(id.x, id.y), palette(count, maximum, dsl::extract<3>(view)));
    }};
}

inline constexpr std::uint32_t reduction_group_size = 64u;

// One full 64-lane group writes one partial sum. Dispatch ceil(input.size()/64)
// full groups: tail lanes contribute zero but still reach every barrier.
[[nodiscard]] inline auto make_reduction_kernel(Buffer<std::uint32_t> input) {
    Callable<std::uint32_t(std::uint32_t)> load_or_zero = [input](UInt index) {
        Var<std::uint32_t> value = 0u;
        if_(index < input->size(), [&] { value.store(input->read(index)); });
        return value.load();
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
            Var<std::uint32_t> sum = 0u;
            for_(reduction_group_size, [&](UInt index) { sum.store(sum.load() + (staged.read(index))); });
            partials.write(threadgroup_id().x, sum.load());
        });
    }};
}

} // namespace runes::examples::workloads
