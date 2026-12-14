// 06_textures_and_mipmaps.cpp
// Mipmapped RGBA32F textures (`generate_mip_chain`, `upload_level`), explicit
// dynamic LOD sampling (`sample_level`), and capability-gated `TextureTable`
// indexed sampling with `sample_level_or`.
//
// Usage: runes-textures-mipmaps [--backend interpreter|cpu|vulkan|metal] [--out mip_strip.ppm]

#include "common/example_helpers.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

using namespace runes;
using namespace runes::examples;

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_compute_backend());
        const auto out_path = parse_value_arg(argc, argv, "--out");
        auto device = create_device_or_skip(backend);

        // Build an 8x8 checkerboard alternating red (1,0,0) and blue (0,0,1).
        // Its coarsest mip (1x1) averages to (0.5, 0, 0.5, 1).
        constexpr std::uint32_t size = 8u;
        std::vector<float4> base(size * size);
        for (std::uint32_t y = 0; y < size; ++y) {
            for (std::uint32_t x = 0; x < size; ++x) {
                const bool even = ((x + y) % 2u) == 0u;
                base[y * size + x] = even ? float4{1.f, 0.f, 0.f, 1.f} : float4{0.f, 0.f, 1.f, 1.f};
            }
        }

        const auto mips = generate_mip_chain(size, size, base);
        auto checker = device.create_texture2d<float4>(size, size, static_cast<std::uint32_t>(mips.size()));
        for (std::uint32_t level = 0; level < mips.size(); ++level) {
            require(checker.upload_level(level, mips[level]));
        }

        auto linear_sampler = device.create_sampler({
            .filter = TextureFilter::linear,
            .address_u = TextureAddressMode::repeat,
            .address_v = TextureAddressMode::repeat,
            .mip_filter = TextureFilter::linear,
        });

        // Sample the checkerboard at four explicit LODs: 0.0, 1.0, 2.0, 3.0.
        const std::array<float, 4> lod_values{0.f, 1.f, 2.f, 3.f};
        auto lods = require(device.create_buffer<float>(std::span{lod_values}));
        auto sampled = device.create_buffer<float4>(lod_values.size());

        Kernel1D sample_mips = [](TextureRead<float4> tex, SamplerRef sampler,
                                  BufferRead<float> lod_buf, BufferWrite<float4> out) {
            const auto i = dispatch_id().x;
            if_(i < out.size(), [&] {
                // Texel center (0, 0) in 8x8 is (0.5/8, 0.5/8) = (0.0625, 0.0625).
                out.write(i, tex.sample_level(sampler, float2{0.0625f, 0.0625f}, lod_buf.read(i)));
            });
        };

        auto mip_shader = require(device.compile(sample_mips));
        CommandEncoder commands;
        require(commands.dispatch(mip_shader(checker, linear_sampler, lods, sampled),
                                  static_cast<std::uint32_t>(lod_values.size())));
        require(require(device.submit(std::move(commands))).wait());

        const auto mip_results = require(sampled.download());
        // LOD 0 hits red texel (0,0); LOD >= 1 averages alternating red/blue to (0.5, 0, 0.5).
        check_near(mip_results[0].x(), 1.0f, 1e-3f, "mip0 red");
        check_near(mip_results[0].z(), 0.0f, 1e-3f, "mip0 blue");
        check_near(mip_results[3].x(), 0.5f, 1e-3f, "mip3 avg red");
        check_near(mip_results[3].z(), 0.5f, 1e-3f, "mip3 avg blue");

        // Demonstrate capability-gated TextureTable + guarded `sample_level_or`.
        bool tested_table = false;
        const auto table_caps = device.texture_table_features();
        if (table_caps.supported && table_caps.enabled && table_caps.max_count >= 2u) {
            auto solid_green = device.create_texture2d<float4>(1u, 1u);
            require(solid_green.upload(std::array{float4{0.f, 1.f, 0.f, 1.f}}));
            auto table = require(device.create_texture_table(std::array{checker, solid_green}));

            auto table_out = device.create_buffer<float4>(3u);
            Kernel1D sample_table = [table](SamplerRef sampler, BufferWrite<float4> out) {
                const auto i = dispatch_id().x;
                if_(i < out.size(), [&] {
                    // Index 2 is out of range and cleanly returns the yellow fallback.
                    const auto fallback = float4{1.f, 1.f, 0.f, 1.f};
                    out.write(i, table->sample_level_or(i, sampler, float2{0.5f, 0.5f}, 3.f, fallback));
                });
            };
            auto table_shader = require(device.compile(sample_table));
            CommandEncoder table_enc;
            require(table_enc.dispatch(table_shader(linear_sampler, table_out), 3u));
            require(require(device.submit(std::move(table_enc))).wait());

            const auto table_res = require(table_out.download());
            check_near(table_res[0].x(), 0.5f, 1e-3f, "table[0] checker mip");
            check_near(table_res[1].y(), 1.0f, 1e-3f, "table[1] solid green");
            check_near(table_res[2].x(), 1.0f, 1e-3f, "table[2] fallback red");
            check_near(table_res[2].y(), 1.0f, 1e-3f, "table[2] fallback green");
            tested_table = true;
        }

        if (out_path) {
            // Render a 128x32 strip showing continuous LOD 0..3 from left to right.
            constexpr std::uint32_t w = 128u, h = 32u;
            auto strip = device.create_texture2d<float4>(w, h);
            Kernel2D draw_strip = [](TextureRead<float4> src, SamplerRef sampler, TextureWrite<float4> dst) {
                const auto p = dispatch_id().xy();
                const auto extent = dst.size();
                if_(all(p.x < extent.x, p.y < extent.y), [&] {
                    const auto u = (cast<float>(p.x) + 0.5f) / cast<float>(extent.x);
                    const auto v = (cast<float>(p.y) + 0.5f) / cast<float>(extent.y);
                    dst.write(p, src.sample_level(sampler, dsl::make_float2(u * 4.f, v), u * 3.f));
                });
            };
            auto strip_shader = require(device.compile(draw_strip));
            CommandEncoder strip_enc;
            require(strip_enc.dispatch(strip_shader(checker, linear_sampler, strip), DispatchSize::two(w, h)));
            require(require(device.submit(std::move(strip_enc))).wait());
            write_ppm(*out_path, w, h, require(strip.download()));
        }

        std::cout << device.name() << ": verified " << mips.size()
                  << " mip levels" << (tested_table ? " and TextureTable" : " (TextureTable unavailable)")
                  << '\n';
    });
}
