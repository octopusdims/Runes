#include "../common/recording.hpp"
#ifdef RUNES_TEST_MSL_GRAPHICS
#include <runes/codegen/msl_graphics.hpp>
#endif
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#include "../../examples/common/reduction.hpp"
#ifdef RUNES_TEST_GRAPHICS
#include "../../examples/common/graphics_workloads.hpp"
#endif

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

using namespace runes;
using namespace runes::examples::workloads;

namespace {
void check(bool valid, const char *message) {
    if (!valid) { throw std::runtime_error{message}; }
}
template<typename T> T require(std::expected<T, Error> result) {
    if (!result) { throw std::runtime_error{result.error().describe()}; }
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) { throw std::runtime_error{result.error().describe()}; }
}

void compile_compute(const ir::Function &function) {
    require(ir::validate(function));
#ifdef RUNES_TEST_MSL
    const auto msl = require(codegen::compile_msl(function));
    check(!msl.source.empty(), "example compute MSL generation returned empty code");
#endif
#ifdef RUNES_TEST_SPIRV
    const auto spirv = require(codegen::compile_spirv(function));
    check(!spirv.words.empty(), "example compute SPIR-V generation returned empty code");
#endif
}

void reduction_semantics(const Device &device) {
    for (std::size_t count : {0u, 1u, 63u, 64u, 65u, 257u, 4097u}) {
        std::vector<std::uint32_t> input(count);
        for (std::size_t i = 0; i < count; ++i) { input[i] = static_cast<std::uint32_t>(i % 17u); }
        const auto expected = std::accumulate(input.begin(), input.end(), std::uint64_t{0});
        check(require(reduce_sum(device, input)) == expected, "example reduction total differs from scalar u64 sum");
        if (input.empty()) { continue; }
        const auto groups = static_cast<std::uint32_t>((count + reduction_group_size - 1u) / reduction_group_size);
        auto source = require(device.create_buffer<std::uint32_t>(input));
        auto partials = device.create_buffer<std::uint32_t>(groups);
        auto kernel = make_reduction_kernel(source);
        check(!kernel.build_error() && runes::tests::bindings(kernel).size() == 1u,
              "reduction load Callable did not capture its input");
        std::size_t barriers = 0;
        for (const auto &block : runes::tests::executable(kernel).blocks) {
            for (const auto &statement : block.statements) {
                barriers += statement.kind == ir::StatementKind::barrier;
            }
        }
        check(barriers == 1u, "example reduction must use exactly one group barrier");
        compile_compute(runes::tests::executable(kernel));
        auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(partials), groups * reduction_group_size));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(partials.download());
        for (std::size_t group = 0; group < groups; ++group) {
            std::uint32_t group_sum = 0;
            for (std::size_t i = group * reduction_group_size;
                 i < std::min(count, (group + 1u) * reduction_group_size); ++i) { group_sum += input[i]; }
            check(actual[group] == group_sum, "tail padding or per-group reduction output is incorrect");
        }
    }
    // Each device group fits u32 while the host total needs u64.
    std::array<std::uint32_t, 129> wide{};
    wide[0] = wide[64] = wide[128] = std::numeric_limits<std::uint32_t>::max();
    check(require(reduce_sum(device, wide)) == 3ull * std::numeric_limits<std::uint32_t>::max(),
          "host aggregation truncated the reduction total to 32 bits");
    const std::array<std::uint32_t, 2> overflow{std::numeric_limits<std::uint32_t>::max(), 1u};
    auto rejected = reduce_sum(device, overflow);
    check(!rejected && rejected.error().code == ErrorCode::invalid_binding,
          "overflowing device group silently wrapped");
}

float4 fractal_reference(std::uint32_t ix, std::uint32_t iy, std::uint32_t width,
                         std::uint32_t height, const float4 &view, std::uint32_t limit) {
    const float cx = (static_cast<float>(ix) + .5f - static_cast<float>(width) * .5f) * view[2] + view[0];
    const float cy = (static_cast<float>(iy) + .5f - static_cast<float>(height) * .5f) * view[2] + view[1];
    float x = 0, y = 0, xx = 0, yy = 0;
    std::uint32_t count = 0;
    while (count < limit && xx + yy <= 4.f) {
        const auto next_y = 2.f * x * y + cy;
        x = xx - yy + cx; y = next_y; xx = x * x; yy = y * y; ++count;
    }
    if (count == limit) { return {0.005f, 0.008f, 0.018f, 1.f}; }
    float t = static_cast<float>(count % 64u) / 64.f + view[3];
    if (t >= 1.f) { t -= 1.f; }
    const float s = 1.f - t;
    return {9.f * s * t * t * t, 15.f * s * s * t * t, 8.5f * s * s * s * t, 1.f};
}

void fractal_semantics(const Device &device) {
    auto camera = device.create_uniform(float4{});
    auto limit = device.create_uniform<std::uint32_t>(0u);
    auto kernel = make_fractal_kernel(camera, limit);
    check(!kernel.build_error() && runes::tests::bindings(kernel).size() == 2u,
          "fractal uniforms were not captured by the shared factory");
    std::size_t uniform_reads = 0;
    const auto entry = runes::tests::executable(kernel).block(runes::tests::executable(kernel).entry_block);
    for (const auto &node : runes::tests::executable(kernel).nodes) {
        if (node.kind != ir::NodeKind::uniform_read) { continue; }
        ++uniform_reads;
        const auto declarations = std::count_if(entry.statements.begin(), entry.statements.end(),
            [&](const auto &statement) {
                return statement.kind == ir::StatementKind::declare_local && statement.operands[1] == node.id;
            });
        check(declarations == 1, "fractal uniform read was moved into device loop/control flow");
    }
    check(uniform_reads == 2u, "fractal must read camera and limit exactly once per pixel");
    compile_compute(runes::tests::executable(kernel));
    auto pipeline = require(device.compile(kernel));
    const std::array<float4, 3> views{{{-.75f,0.f,.18f,0.f}, {.32f,.04f,.025f,.2f}, {-1.1f,.2f,.05f,.95f}}};
    for (std::uint32_t frame = 0; frame < views.size(); ++frame) {
        const auto width = 17u + frame, height = 19u + frame;
        const auto maximum = 8u + frame;
        auto image = device.create_texture2d(width, height);
        CommandEncoder commands;
        require(commands.update(camera, views[frame])); require(commands.update(limit, maximum));
        require(commands.dispatch(pipeline(image), DispatchSize::two(width, height)));
        require(require(device.submit(std::move(commands))).wait());
        const auto pixels = require(image.download());
        for (std::uint32_t y = 0; y < height; ++y) {
            for (std::uint32_t x = 0; x < width; ++x) {
                const auto expected = fractal_reference(x, y, width, height, views[frame], maximum);
                const auto &actual = pixels[y * width + x];
                for (std::size_t channel = 0; channel < 4; ++channel) {
                    check(std::isfinite(actual[channel]) && std::abs(actual[channel] - expected[channel]) <= 1e-6f,
                          "shared fractal workload changed its scalar FP32 output");
                }
            }
        }
    }
}

#ifdef RUNES_TEST_GRAPHICS
void raster_table(const Device &compute, bool native) {
    const auto features = compute.texture_table_features();
    if (!features.enabled || features.max_count < 2) return;
    auto red = compute.create_texture2d(1, 1);
    auto green = compute.create_texture2d(1, 1);
    require(red.upload(std::array{float4{1, 0, 0, 1}}));
    require(green.upload(std::array{float4{0, 1, 0, 1}}));
    const auto images = require(compute.create_texture_table(std::array{red, green}));
    const auto sampler = compute.create_sampler();
    auto vs = graphics::vertex_shader<TexturedVertex, TexturedVaryings>([=](auto in, auto out) {
        const auto color = images->sample_level(0u, sampler, in.uv, 0.f);
        out.position = dsl::make_float4(in.position.x, in.position.y, 0.f, color.x);
        out.uv = in.uv;
    });
    auto fs = graphics::fragment_shader<TexturedVaryings>([=](auto in) {
        const auto index = select(in.uv.x < .5f, 0u, 1u);
        return images->sample_level(index, sampler, in.uv, 0.f);
    });
    check(!vs.build_error() && !fs.build_error(), "raster texture table recording failed");
#ifdef RUNES_TEST_MSL_GRAPHICS
    const auto msl = require(codegen::compile_graphics_msl(vs.ir_function(), fs.ir_function(),
                                                           graphics::vertex_layout<TexturedVertex>()));
    check(msl.vertex_bindings.uses_argument_buffer && msl.vertex_bindings.argument_buffer_slot == 1 &&
              msl.fragment_bindings.uses_argument_buffer && msl.fragment_bindings.argument_buffer_slot == 0 &&
              msl.source.contains("RunesVertexTextures") && msl.source.contains("RunesFragmentTextures") &&
              msl.source.contains("].sample(arg"), "raster argument buffers collide with direct Metal bindings");
#endif
    if (!native) return;
    auto device = require(graphics::create_device(compute));
    auto pipeline = require(device.compile(vs, fs));
    auto vertices = device.create_vertex_buffer<TexturedVertex>(textured_vertices);
    auto indices = device.create_index_buffer<std::uint16_t>(triangle_indices);
    auto target = device.create_render_target(32u, 32u);
    graphics::RenderEncoder render;
    require(render.begin_pass(target));
    require(render.draw_indexed(pipeline.bind(vertices, indices), 3u));
    require(render.end_pass());
    require(require(device.submit(std::move(render))).wait());
    const auto pixels = require(target.download());
    check(pixels[16u * 32u + 12u] == float4{1, 0, 0, 1} && pixels[16u * 32u + 20u] == float4{0, 1, 0, 1},
          "raster texture table interpolation or indexing failed");
}

void texture_semantics(const Device &compute, bool native) {
    auto image = compute.create_texture2d(2u, 1u);
    const std::array<float4, 2> texels{{{.8f,.15f,.05f,1.f}, {.1f,.7f,.3f,1.f}}};
    require(image.upload(texels));
    auto sampler = compute.create_sampler();
    const float4 tint_value{.5f,.75f,.25f,1.f};
    auto tint = compute.create_uniform(tint_value);
    auto vertex = make_textured_vertex_shader();
    auto fragment = make_textured_fragment_shader(image, sampler, tint);
    check(!vertex.build_error() && !fragment.build_error() && runes::tests::bindings(fragment).size() == 3u,
          "textured example did not capture image, sampler, and tint through Callable");
    require(ir::validate(runes::tests::executable(vertex)));
    require(ir::validate(runes::tests::executable(fragment)));
    const auto layout = graphics::vertex_layout<TexturedVertex>();
    require(graphics::validate_graphics_pipeline(
        runes::tests::executable(vertex), runes::tests::executable(fragment), layout));
#ifdef RUNES_TEST_MSL_GRAPHICS
    const auto msl = require(
        codegen::compile_graphics_msl(runes::tests::executable(vertex), runes::tests::executable(fragment), layout));
    check(!msl.source.empty(), "textured example graphics MSL generation returned empty code");
#endif
#ifdef RUNES_TEST_SPIRV
    codegen::SpirvOptions vertex_options;
    vertex_options.vertex_stride = layout.stride();
    for (const auto &attribute : layout.attributes()) {
        vertex_options.attributes.push_back({attribute.location, attribute.type, attribute.offset});
    }
    vertex_options.varyings.push_back({0u, 0u, runes::type_of<float2>()});
    codegen::SpirvOptions fragment_options;
    fragment_options.varyings = vertex_options.varyings;
    check(!require(codegen::compile_spirv(runes::tests::executable(vertex), vertex_options)).words.empty(),
          "textured example vertex SPIR-V generation returned empty code");
    check(!require(codegen::compile_spirv(runes::tests::executable(fragment), fragment_options)).words.empty(),
          "textured example fragment SPIR-V generation returned empty code");
#endif
    if (!native) { return; }
    auto device = require(graphics::create_device(compute));
    auto pipeline = require(device.compile(vertex, fragment));
    auto vertices = device.create_vertex_buffer<TexturedVertex>(textured_vertices);
    auto indices = device.create_index_buffer<std::uint16_t>(triangle_indices);
    auto target = device.create_render_target(32u,32u);
    graphics::RenderEncoder render;
    require(render.begin_pass(target));
    require(render.draw_indexed(pipeline.bind(vertices, indices), 3u));
    require(render.end_pass()); require(require(device.submit(std::move(render))).wait());
    const auto pixels = require(target.download());
    const std::array<std::size_t, 2> interior{16u * 32u + 12u, 16u * 32u + 20u};
    for (std::size_t i = 0; i < interior.size(); ++i) {
        for (std::size_t channel = 0; channel < 4; ++channel) {
            check(std::abs(pixels[interior[i]][channel] - texels[i][channel] * tint_value[channel]) < 1e-5f,
                  "texture UV interpolation, sampling, or captured tint produced an incorrect interior pixel");
        }
    }
    const auto &background = pixels[1u * 32u + 1u];
    check(background[0] == 0.f && background[1] == 0.f && background[2] == 0.f && background[3] == 1.f,
          "textured triangle overwrote the background");
}
#endif
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string_view backend = argc > 1 ? argv[1] : "";
        auto selected = tests::create_device(backend);
        if (!selected) {
            std::cerr << selected.error().describe() << '\n';
            return selected.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        auto device = std::move(*selected);
        reduction_semantics(device);
        fractal_semantics(device);
#ifdef RUNES_TEST_GRAPHICS
        texture_semantics(device, backend == "--metal" || backend == "--vulkan");
        raster_table(device, backend == "--metal" || backend == "--vulkan");
        if (backend == "--cpu") {
            auto raster = graphics::create_device(device);
            check(!raster && raster.error().code == ErrorCode::unsupported,
                  "CPU unexpectedly provided a native raster extension");
        }
#endif
        std::cout << "real example workload semantics passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
