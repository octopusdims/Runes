// Reverse-mode ad::grad through a 3-bounce Cornell box path tracer.
// Recovers wall albedos, hero sphere color, and ceiling radiance from neutral clay.
// Usage: runes-autodiff-inverse [--backend vulkan|metal|cpu|interpreter] [--steps N] [--grid G] [--frames F] [--out inverse.ppm]

#include "common/sequence.hpp"
#include "scene.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>

using namespace runes;
using namespace runes::examples;
using namespace runes::examples::cornell_ad;

int main(int argc, char **argv) {
    return run_example([&] {
        auto device = create_device_or_skip(parse_backend_arg(argc, argv, default_compute_backend()));
        const unsigned steps = parse_uint_arg(argc, argv, "--steps", 40u);
        const unsigned grid = parse_uint_arg(argc, argv, "--grid", 48u, 256u);
        const auto out_arg = parse_value_arg(argc, argv, "--out");
        const unsigned frames_count = parse_uint_arg(argc, argv, "--frames", out_arg ? 1u : 0u);
        const bool render_video = out_arg.has_value() && frames_count > 1u;
        const unsigned vis_w = render_video ? 960u : 1280u;
        const unsigned vis_h = render_video ? 600u : 800u;

        auto trace_pt = make_path_tracer();

        Callable<float(float2, float4, float2, float3, float3, float3, float3, float3)> pixel_loss =
            [trace_pt](Float2 uv, Float4 rng01, Float2 rng2, Float3 target,
                       Float3 left_col, Float3 right_col, Float3 sph_col, Float3 light_emit) {
                const auto pred = trace_pt(uv, rng01, rng2, left_col, right_col, sph_col, light_emit);
                const auto diff = pred - target;
                return dot(diff, diff);
            };
        const auto d_loss = require(ad::grad(pixel_loss));

        Kernel2D eval_grad = [=](BufferWrite<float4> out_dl, BufferWrite<float4> out_dr,
                                 BufferWrite<float4> out_ds, BufferWrite<float4> out_de,
                                 UInt step_seed,
                                 Float3 t_left, Float3 t_right, Float3 t_sph, Float3 t_emit,
                                 Float3 left, Float3 right, Float3 sph, Float3 emit) {
            const auto id = dispatch_id(), size = dispatch_size();
            const auto base_seed = (id.y * size.x + id.x) * 97u + step_seed * 1931u;
            const auto uv = dsl::make_float2(
                (cast<float>(id.x) + 0.5f) / cast<float>(size.x) * 2.f - 1.f,
                1.f - (cast<float>(id.y) + 0.5f) / cast<float>(size.y) * 2.f);

            Var<float3> acc_dl = dsl::make_float3(0.f, 0.f, 0.f);
            Var<float3> acc_dr = dsl::make_float3(0.f, 0.f, 0.f);
            Var<float3> acc_ds = dsl::make_float3(0.f, 0.f, 0.f);
            Var<float3> acc_de = dsl::make_float3(0.f, 0.f, 0.f);
            Var<float> acc_loss = 0.f;

            Var<std::uint32_t> k = 0u;
            while_([&] { return k < 8u; }, [&] {
                const auto s = base_seed + k * 13u;
                const auto r01 = dsl::make_float4(hash01(s + 1u), hash01(s + 2u),
                                                  hash01(s + 3u), hash01(s + 4u));
                const auto r2 = dsl::make_float2(hash01(s + 5u), hash01(s + 6u));
                const auto target = trace_pt(uv, r01, r2, t_left, t_right, t_sph, t_emit);
                const auto g = d_loss(uv, r01, r2, target, left, right, sph, emit);
                acc_dl = acc_dl + g.get<4>();
                acc_dr = acc_dr + g.get<5>();
                acc_ds = acc_ds + g.get<6>();
                acc_de = acc_de + g.get<7>();
                acc_loss = acc_loss + pixel_loss(uv, r01, r2, target, left, right, sph, emit);
                k += 1u;
            });

            const auto inv_spp = 1.f / 8.f;
            const auto idx = id.y * size.x + id.x;
            out_dl.write(idx, dsl::make_float4(acc_dl.x * inv_spp, acc_dl.y * inv_spp, acc_dl.z * inv_spp, acc_loss * inv_spp));
            out_dr.write(idx, dsl::make_float4(acc_dr.x * inv_spp, acc_dr.y * inv_spp, acc_dr.z * inv_spp, 0.f));
            out_ds.write(idx, dsl::make_float4(acc_ds.x * inv_spp, acc_ds.y * inv_spp, acc_ds.z * inv_spp, 0.f));
            out_de.write(idx, dsl::make_float4(acc_de.x * inv_spp, acc_de.y * inv_spp, acc_de.z * inv_spp, 0.f));
        };

        Kernel2D render_split = [=](BufferWrite<float4> image,
                                    Float3 t_left, Float3 t_right, Float3 t_sph, Float3 t_emit,
                                    Float3 left, Float3 right, Float3 sph, Float3 emit) {
            const auto id = dispatch_id(), size = dispatch_size();
            const auto half_w = size.x / 2u;
            const auto is_right = id.x >= half_w;
            const auto local_x = select(is_right, id.x - half_w, id.x);
            const auto aspect = cast<float>(half_w) / cast<float>(size.y);

            const auto c_left = select(is_right, left, t_left);
            const auto c_right = select(is_right, right, t_right);
            const auto c_sph = select(is_right, sph, t_sph);
            const auto c_emit = select(is_right, emit, t_emit);

            Var<float3> rad = dsl::make_float3(0.f, 0.f, 0.f);
            Var<std::uint32_t> k = 0u;
            const auto spp = 512u;
            while_([&] { return k < spp; }, [&] {
                const auto s = (id.y * half_w + local_x) * 313u + k * 19u;
                const auto uv = dsl::make_float2(
                    ((cast<float>(local_x) + hash01(s + 7u)) / cast<float>(half_w) * 2.f - 1.f) * aspect,
                    1.f - (cast<float>(id.y) + hash01(s + 8u)) / cast<float>(size.y) * 2.f);
                const auto r01 = dsl::make_float4(hash01(s + 1u), hash01(s + 2u),
                                                  hash01(s + 3u), hash01(s + 4u));
                const auto r2 = dsl::make_float2(hash01(s + 5u), hash01(s + 6u));
                rad = rad + trace_pt(uv, r01, r2, c_left, c_right, c_sph, c_emit);
                k += 1u;
            });

            const auto x = rad * (0.85f / float(spp));
            const auto mapped = saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
            const auto srgb = pow(max(mapped, dsl::make_float3(1e-5f, 1e-5f, 1e-5f)),
                                  dsl::make_float3(0.4545f, 0.4545f, 0.4545f));
            const auto on_split = any(id.x == half_w, id.x + 1u == half_w);
            const auto pixel = select(on_split, dsl::make_float3(0.92f, 0.90f, 0.86f), srgb);
            image.write(id.y * size.x + id.x, dsl::make_float4(pixel.x, pixel.y, pixel.z, 1.f));
        };

        auto grad_pipe = require(device.compile(eval_grad));
        auto vis_pipe = require(device.compile(render_split));

        // Ground-truth Cornell box parameters vs. neutral clay starting guess.
        const float3 t_left{0.82f, 0.15f, 0.11f}, t_right{0.14f, 0.62f, 0.28f};
        const float3 t_sph{0.92f, 0.64f, 0.22f}, t_emit{12.f, 10.5f, 8.5f};
        float3 left{0.55f, 0.55f, 0.55f}, right{0.55f, 0.55f, 0.55f};
        float3 sph{0.55f, 0.55f, 0.55f}, emit{7.5f, 7.5f, 7.5f};

        const auto n_cells = static_cast<std::size_t>(grid) * grid;
        auto buf_dl = device.create_buffer<float4>(n_cells);
        auto buf_dr = device.create_buffer<float4>(n_cells);
        auto buf_ds = device.create_buffer<float4>(n_cells);
        auto buf_de = device.create_buffer<float4>(n_cells);
        auto buf_vis = out_arg ? std::optional{device.create_buffer<float4>(vis_w * vis_h)} : std::nullopt;

        auto save_frame = [&](unsigned frame_idx) {
            if (!out_arg) return;
            CommandEncoder enc;
            require(enc.dispatch(vis_pipe(*buf_vis, t_left, t_right, t_sph, t_emit,
                                          left, right, sph, emit),
                                 DispatchSize::two(vis_w, vis_h)));
            require(require(device.submit(std::move(enc))).wait());
            const std::filesystem::path base{*out_arg};
            const auto file = render_video
                ? base.parent_path() / (base.stem().string() + "-" + std::to_string(frame_idx) + ".ppm")
                : base;
            write_ppm(file.string(), vis_w, vis_h, require(buf_vis->download()));
        };

        float first_loss = 0.f, last_loss = 0.f;
        const float inv_n = 1.f / static_cast<float>(n_cells);

        for (unsigned s = 0; s < steps; ++s) {
            if (render_video && s < frames_count) save_frame(s);
            CommandEncoder enc;
            require(enc.dispatch(grad_pipe(buf_dl, buf_dr, buf_ds, buf_de, s,
                                           t_left, t_right, t_sph, t_emit,
                                           left, right, sph, emit),
                                 DispatchSize::two(grid, grid)));
            require(require(device.submit(std::move(enc))).wait());

            const auto dl = require(buf_dl.download()), dr = require(buf_dr.download());
            const auto ds = require(buf_ds.download()), de = require(buf_de.download());
            float3 gl{}, gr{}, gs{}, ge{};
            float loss = 0.f;
            for (std::size_t i = 0; i < dl.size(); ++i) {
                for (unsigned c = 0; c < 3; ++c) {
                    gl[c] += dl[i][c]; gr[c] += dr[i][c];
                    gs[c] += ds[i][c]; ge[c] += de[i][c];
                }
                loss += dl[i][3];
            }
            loss *= inv_n;
            if (s == 0) first_loss = loss;
            last_loss = loss;

            for (unsigned c = 0; c < 3; ++c) {
                left[c] = std::clamp(left[c] - 0.045f * gl[c] * inv_n, 0.04f, 0.96f);
                right[c] = std::clamp(right[c] - 0.045f * gr[c] * inv_n, 0.04f, 0.96f);
                sph[c] = std::clamp(sph[c] - 0.09f * gs[c] * inv_n, 0.04f, 0.96f);
                emit[c] = std::clamp(emit[c] - 1.6f * ge[c] * inv_n, 1.0f, 20.0f);
            }
        }
        if (out_arg && !render_video) save_frame(0);

        check(last_loss < first_loss * 0.5f, "inverse path tracing did not reduce loss");
        std::cout << std::fixed << std::setprecision(5)
                  << "loss " << first_loss << " -> " << last_loss
                  << " left=(" << left[0] << ", " << left[1] << ", " << left[2] << ")"
                  << " emit=(" << emit[0] << ", " << emit[1] << ", " << emit[2] << ")\n";
    });
}
