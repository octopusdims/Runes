#include "../common/artifact_snapshot.hpp"
#include <runes/graphics.hpp>
#include "immutable_bindings.hpp"
#include "../common/backend_device.hpp"
#include "../common/msl_local_cases.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>

using namespace runes;
using namespace runes::graphics;

namespace {

struct Vertex {
    float2 position;
    float4 color;
};

using VertexInputs = StageIO<
    Attribute<"position", float2, 0u>,
    Attribute<"color", float4, 1u>>;
using VertexOutputs = StageIO<
    Position,
    Varying<"color", float4, 0u>>;
using FragmentInputs = StageIO<Varying<"color", float4, 0u>>;
using FragmentOutputs = StageIO<Color<0u, float4>>;
using TexturedVertexInputs = StageIO<
    Attribute<"position", float2, 0u>,
    Attribute<"uv", float2, 1u>>;
using TexturedVertexOutputs = StageIO<
    Position,
    Varying<"uv", float2, 0u>>;
using TexturedFragmentInputs = StageIO<Varying<"uv", float2, 0u>>;
using TexturedResources = ResourceContract<
    Resource<"image", TextureRead<float4>>,
    Resource<"linear_sampler", SamplerRef>>;

template<typename T>
T require(std::expected<T, Error> result, const char *operation) {
    if (!result) {
        std::cerr << operation << ": " << result.error().describe() << '\n';
        if (!result.error().generated_source.empty()) {
            std::cerr << result.error().generated_source << '\n';
        }
        std::exit(1);
    }
    runes::tests::snapshot_result(*result);
    return std::move(*result);
}

void require(std::expected<void, Error> result, const char *operation) {
    if (!result) {
        std::cerr << operation << ": " << result.error().describe() << '\n';
        std::exit(1);
    }
}

auto control_flow_color() {
    Var<std::uint32_t> outer = 0u, outer_tests = 0u, inner_tests = 0u, sum = 0u;
    while_([&] {
        outer_tests.store(outer_tests.load() + (1u));
        return outer.load() < 3u;
    }, [&] {
        outer.store(outer.load() + (1u));
        Var<std::uint32_t> inner = 0u;
        while_([&] {
            inner_tests.store(inner_tests.load() + (1u));
            return inner.load() < 5u;
        }, [&] {
            inner.store(inner.load() + (1u));
            if_(inner.load() == 2u, [&] { continue_(); });
            if_(inner.load() == 4u, [&] { break_(); });
            sum.store(sum.load() + (outer.load() * 10u + inner.load()));
        });
        if_(outer.load() == 2u, [&] { continue_(); });
        sum.store(sum.load() + (100u));
    });

    Var<std::uint32_t> source = 1u, condition_checks = 0u;
    const auto reused = source.load() == 1u;
    if_(reused, [&] { condition_checks.store(condition_checks.load() + (1u)); });
    source.store(2u);
    if_(reused, [&] { condition_checks.store(condition_checks.load() + (2u)); });

    const auto snapshot = source.load() == 2u;
    source.store(3u);
    if_(snapshot, [&] { condition_checks.store(condition_checks.load() + (4u)); });

    // Writes in either child block require the condition declaration to survive.
    Var<bool> assigned_in_then = def(true);
    if_else(assigned_in_then.load(), [&] {
        assigned_in_then.store(false);
        condition_checks.store(condition_checks.load() + (8u));
    }, [&] { condition_checks.store(condition_checks.load() + (100u)); });
    Var<bool> assigned_in_else = def(false);
    if_else(assigned_in_else.load(), [&] { condition_checks.store(condition_checks.load() + (100u)); }, [&] {
        assigned_in_else.store(true);
        condition_checks.store(condition_checks.load() + (16u));
    });

    return dsl::make_float4(cast<float>(outer_tests.load()), cast<float>(inner_tests.load()),
                            cast<float>(sum.load()), cast<float>(condition_checks.load()));
}

} // namespace

int main(int argc, char **argv) {
    auto make_device = [&]() -> std::expected<graphics::Device, Error> {
#if defined(RUNES_TEST_METAL)
        constexpr auto default_backend = "--metal";
#else
        constexpr auto default_backend = "--vulkan";
#endif
        auto compute = tests::create_device(argc > 1 ? argv[1] : default_backend);
        if (!compute) return std::unexpected(compute.error());
        return graphics::create_device(*compute);
    };
    auto maybe_device = make_device();
    if (!maybe_device) {
        std::cerr << "Graphics unavailable: " << maybe_device.error().describe() << '\n';
        return maybe_device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
    }
    auto device = std::move(*maybe_device);
    try {
        const auto compute = device.compute_device();
        auto extension = compute.implementation()->extension(GraphicsDeviceImpl::extension_name);
        if (!extension) throw std::runtime_error{extension.error().describe()};
        tests::check_immutable_raster_bindings(compute, std::dynamic_pointer_cast<GraphicsDeviceImpl>(*extension));
    } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }

    auto vertex_shader = make_vertex_shader<VertexInputs, VertexOutputs>(
        [](VertexInput<VertexInputs> input, VertexOutput<VertexOutputs> output) {
            const auto position = input.get<0u>();
            const auto clip = dsl::make_float4(dsl::extract<0u>(position),
                                               dsl::extract<1u>(position), 0.0f, 1.0f);
            const auto columns = dsl::make_float4x4(
                float4{}, clip, float4{}, float4{});
            output.position(dsl::extract<1u>(columns));
            output.set<0u>(input.get<1u>());
        });
    auto fragment_shader = make_fragment_shader<FragmentInputs, FragmentOutputs>(
        [](FragmentInput<FragmentInputs> input,
           FragmentOutput<FragmentOutputs> output) {
            output.color(input.get<0u>());
        });

    VertexLayout layout{sizeof(Vertex)};
    layout.attribute<float2>(0u, offsetof(Vertex, position))
          .attribute<float4>(1u, offsetof(Vertex, color));
    auto pipeline = require(device.compile<Vertex>(
        vertex_shader, fragment_shader, layout,
        PipelineDesc{.cull = CullMode::none,
                     .blend = BlendState{.enabled = false},
                     .depth = DepthState{.enabled = true,
                                         .write_enabled = true,
                                         .compare = CompareFunction::less}}),
        "compile graphics pipeline");

    CompilationDiagnostics cache_hit, changed_policy, invalid_source;
    const PipelineDesc same_state{.depth = {.enabled = true}};
    auto again = require(device.compile<Vertex>(vertex_shader, fragment_shader, layout, same_state,
        {.diagnostics = &cache_hit}), "compile cached graphics pipeline");
    if (!cache_hit.backend_cache_hit || !cache_hit.vertex_preparation || !cache_hit.fragment_preparation ||
        cache_hit.graphics_codegen_ms.has_value()) {
        std::cerr << "cached raster compilation lost current preparation diagnostics\n";
        return 1;
    }
    auto policy_pipeline = require(device.compile<Vertex>(vertex_shader, fragment_shader, layout, same_state,
        {.max_specializations_per_region = 0, .diagnostics = &changed_policy}), "compile changed raster policy");
    if (changed_policy.backend_cache_hit) {
        std::cerr << "raster cache ignored preparation policy\n";
        return 1;
    }
    VertexLayout invalid_layout{sizeof(Vertex)};
    invalid_layout.attribute<float4>(0u, offsetof(Vertex, position));
    auto invalid_compile = device.compile<Vertex>(vertex_shader, fragment_shader, invalid_layout, same_state,
        {.diagnostics = &invalid_source});
    if (invalid_compile || invalid_source.backend_cache_lookup) {
        std::cerr << "raster cache bypassed source contract validation\n";
        return 1;
    }

    const std::array<Vertex, 3> vertices{
        Vertex{.position = {-0.8f, -0.8f}, .color = {1.0f, 0.0f, 0.0f, 1.0f}},
        Vertex{.position = { 0.8f, -0.8f}, .color = {0.0f, 1.0f, 0.0f, 1.0f}},
        Vertex{.position = { 0.0f,  0.8f}, .color = {0.0f, 0.0f, 1.0f, 1.0f}},
    };
    const std::array<std::uint16_t, 3> indices{0u, 1u, 2u};
    auto vertex_buffer = device.create_vertex_buffer<Vertex>(std::span{vertices});
    auto index_buffer = device.create_index_buffer<std::uint16_t>(std::span{indices});
    auto target = device.create_render_target(64u, 64u);
    auto depth = device.create_depth_target(64u, 64u);

    RenderEncoder clear_only;
    require(clear_only.begin_pass(target, {.clear_color = {0.25f, 0.5f, 0.75f, 1.f}}, &depth), "begin clear-only pass");
    require(clear_only.end_pass(), "end clear-only pass");
    require(require(device.submit(std::move(clear_only)), "submit clear-only pass").wait(), "wait clear-only pass");
    for (const auto &pixel : require(target.download(), "read clear-only pass"))
        if (pixel != float4{0.25f, 0.5f, 0.75f, 1.f}) {
            std::cerr << "clear-only pass did not clear the entire attachment\n";
            return 1;
        }
    RenderEncoder noop;
    require(noop.begin_pass(target, {.clear = false}), "begin empty load pass");
    require(noop.end_pass(), "end empty load pass");
    CommandEncoder no_commands;
    require(device.append(no_commands, std::move(noop)), "append empty load pass");
    if (!no_commands.empty()) return 1;

    RenderEncoder encoder;
    require(encoder.begin_pass(target,
                               RenderPassDesc{.clear_color = {0.0f, 0.0f, 0.0f, 1.0f}},
                               &depth), "begin render pass");
    require(encoder.set_viewport(Viewport{.width = 64.0, .height = 64.0}),
            "set viewport");
    require(encoder.set_scissor(ScissorRect{.width = 64u, .height = 64u}),
            "set scissor");
    require(encoder.draw_indexed(pipeline.bind(vertex_buffer, index_buffer), 3u),
            "draw indexed triangle");
    require(encoder.draw_indexed(pipeline.bind(vertex_buffer, index_buffer), 3u,
                                 0u, 1u),
            "draw second indexed instance batch");
    if (encoder.dependency_count() != 0u) {
        std::cerr << "draws within one pass created a command dependency\n";
        return 1;
    }
    require(encoder.end_pass(), "end render pass");
    auto submission = require(device.submit(std::move(encoder)), "submit render pass");
    require(submission.wait(), "wait render pass");

    const auto pixels = require(target.download(), "read back render target");
    const auto center = pixels[32u * 64u + 32u];
    const auto corner = pixels[2u * 64u + 2u];
    const auto center_sum = center[0] + center[1] + center[2];
    if (!(center_sum > 0.8f && center[3] > 0.99f &&
          std::abs(corner[0]) < 1e-6f && std::abs(corner[1]) < 1e-6f &&
          std::abs(corner[2]) < 1e-6f)) {
        std::cerr << "offscreen triangle readback did not contain expected pixels: center="
                  << center[0] << ',' << center[1] << ',' << center[2] << ','
                  << center[3] << '\n';
        return 1;
    }

    // Test both raster stages independently; the other stage only passes color through.
    for (bool lifetimes : {false, true}) {
        for (bool in_vertex : {true, false}) {
            auto control_vertex = make_vertex_shader<VertexInputs, VertexOutputs>(
                [in_vertex, lifetimes](VertexInput<VertexInputs> input, VertexOutput<VertexOutputs> output) {
                    const auto position = input.get<0u>();
                    output.position(dsl::make_float4(dsl::extract<0u>(position),
                                                     dsl::extract<1u>(position), 0.0f, 1.0f));
                    if (in_vertex) {
                        if (lifetimes) { output.set<0u>(tests::local_lifetime_values()); }
                        else { output.set<0u>(control_flow_color()); }
                    }
                    else { output.set<0u>(input.get<1u>()); }
                });
            auto control_fragment = make_fragment_shader<FragmentInputs, FragmentOutputs>(
                [in_vertex, lifetimes](FragmentInput<FragmentInputs> input, FragmentOutput<FragmentOutputs> output) {
                    if (in_vertex) { output.color(input.get<0u>()); }
                    else if (lifetimes) { output.color(tests::local_lifetime_values()); }
                    else { output.color(control_flow_color()); }
                });
            auto control_pipeline = require(device.compile<Vertex>(
                control_vertex, control_fragment, layout,
                PipelineDesc{.cull = CullMode::none, .blend = BlendState{.enabled = false}}),
                "compile raster control-flow pipeline");
            auto control_target = device.create_render_target(32u, 32u);
            RenderEncoder control_encoder;
            require(control_encoder.begin_pass(control_target), "begin raster control-flow pass");
            require(control_encoder.draw_indexed(
                control_pipeline.bind(vertex_buffer, index_buffer), 3u), "draw raster control-flow triangle");
            require(control_encoder.end_pass(), "end raster control-flow pass");
            require(require(device.submit(std::move(control_encoder)),
                            "submit raster control-flow pass").wait(), "wait raster control-flow pass");
            const auto control_pixels = require(control_target.download(), "read raster control-flow target");
            const auto actual = control_pixels[16u * 32u + 16u];
            const auto expected = lifetimes ? float4{0.0f, 12.0f, 18.0f, 4.0f}
                                            : float4{4.0f, 12.0f, 332.0f, 31.0f};
            for (std::size_t channel = 0; channel < 4u; ++channel) {
                if (!(std::abs(actual[channel] - expected[channel]) < 0.001f)) {
                    std::cerr << (in_vertex ? "vertex" : "fragment")
                              << " control-flow readback was {" << actual[0] << ',' << actual[1]
                              << ',' << actual[2] << ',' << actual[3] << "}, expected {"
                              << expected[0] << ',' << expected[1] << ',' << expected[2]
                              << ',' << expected[3] << "}\n";
                    return 1;
                }
            }
        }
    }

    auto textured_vertex = make_vertex_shader<TexturedVertexInputs,
                                               TexturedVertexOutputs>(
        [](VertexInput<TexturedVertexInputs> input,
           VertexOutput<TexturedVertexOutputs> output) {
            const auto position = input.get<0u>();
            output.position(dsl::make_float4(dsl::extract<0u>(position),
                                             dsl::extract<1u>(position),
                                             0.0f, 1.0f));
            output.set<0u>(input.get<1u>());
        });
    auto textured_fragment =
        make_fragment_shader<TexturedFragmentInputs, FragmentOutputs,
                             TexturedResources>(
            [](FragmentInput<TexturedFragmentInputs> input,
               FragmentOutput<FragmentOutputs> output, auto resources) {
                const auto image = resources.template get<"image">();
                const auto sampler = resources.template get<"linear_sampler">();
                output.color(image.sample_level(sampler, input.get<0u>(), 0.0f));
            });
    VertexLayout textured_layout{sizeof(Vertex)};
    textured_layout.attribute<float2>(0u, offsetof(Vertex, position))
                   .attribute<float2>(1u, offsetof(Vertex, color));
    auto textured_pipeline = require(device.compile<Vertex>(
        textured_vertex, textured_fragment, textured_layout),
        "compile textured pipeline");
    const std::array<float4, 1> texel{float4{0.8f, 0.2f, 0.6f, 1.0f}};
    auto image = device.create_texture2d<float4>(1u, 1u);
    require(image.upload(std::span{texel}), "upload sampled texture");
    auto sampler = device.create_sampler(SamplerDesc{.filter = TextureFilter::linear});
    auto fragment_resources = bind_resources<TexturedResources>(
        graphics::bind<"linear_sampler">(sampler),
        graphics::bind<"image">(image));
    auto textured_target = device.create_render_target(32u, 32u);
    RenderEncoder textured_encoder;
    require(textured_encoder.begin_pass(textured_target), "begin textured pass");
    require(textured_encoder.draw_indexed(
        textured_pipeline.bind(vertex_buffer, index_buffer,
                               ResourceSet<EmptyResources>{},
                               std::move(fragment_resources)), 3u),
        "draw textured triangle");
    require(textured_encoder.end_pass(), "end textured pass");
    auto textured_submission = require(
        device.submit(std::move(textured_encoder)), "submit textured pass");
    require(textured_submission.wait(), "wait textured pass");
    const auto textured_pixels = require(textured_target.download(),
                                         "read textured target");
    const auto textured_center = textured_pixels[16u * 32u + 16u];
    if (!(std::abs(textured_center[0] - 0.8f) < 0.02f &&
          std::abs(textured_center[1] - 0.2f) < 0.02f &&
          std::abs(textured_center[2] - 0.6f) < 0.02f)) {
        std::cerr << "named texture/sampler binding produced the wrong pixel\n";
        return 1;
    }

    auto feedback_resources = bind_resources<TexturedResources>(
        graphics::bind<"image">(textured_target.texture()),
        graphics::bind<"linear_sampler">(sampler));
    RenderEncoder feedback_encoder;
    require(feedback_encoder.begin_pass(textured_target), "begin feedback diagnostic");
    auto feedback = feedback_encoder.draw_indexed(
        textured_pipeline.bind(vertex_buffer, index_buffer,
                               ResourceSet<EmptyResources>{},
                               std::move(feedback_resources)),
        3u);
    if (feedback || feedback.error().code != ErrorCode::invalid_control_flow) {
        std::cerr << "render-target feedback was not rejected before Metal\n";
        return 1;
    }
    require(feedback_encoder.end_pass(), "end feedback diagnostic");

    // Compute, raster, and compute again share persistent resources and one command buffer.
    auto compute = device.compute_device();
    auto same_device_view = require(graphics::create_device(compute), "create graphics extension view");
    if (same_device_view.compute_device().id() != compute.id()) {
        std::cerr << "graphics extension created an independent device\n";
        return 1;
    }
    Kernel1D paint = [](TextureWrite<float4> destination) {
        destination.write(dsl::make_uint2(0u, 0u), dsl::make_float4(0.1f, 0.7f, 0.3f, 1.0f));
    };
    Kernel1D inspect = [](TextureRead<float4> source, BufferWrite<float4> result) {
        result.write(def(0u), source.read(dsl::make_uint2(16u, 16u)));
    };
    auto paint_pipeline = require(compute.compile(paint), "compile compute texture producer");
    auto inspect_pipeline = require(compute.compile(inspect), "compile compute render consumer");
    auto inspected = compute.create_buffer<float4>(1);
    const auto native_image = image.binding().texture->native_handle();
    RenderEncoder render_chain;
    require(render_chain.begin_pass(textured_target), "begin shared-device pass");
    require(render_chain.draw_indexed(textured_pipeline.bind(vertex_buffer, index_buffer,
        ResourceSet<EmptyResources>{}, bind_resources<TexturedResources>(
            graphics::bind<"image">(image), graphics::bind<"linear_sampler">(sampler))), 3),
        "record shared-device draw");
    require(render_chain.end_pass(), "end shared-device pass");
    CommandEncoder chain;
    require(chain.dispatch(paint_pipeline(image), 1, 1), "record compute producer");
    require(same_device_view.append(chain, std::move(render_chain)), "append raster extension commands");
    require(chain.dispatch(inspect_pipeline(textured_target.texture(), inspected), 1, 1),
            "record compute consumer");
    auto readback = require(chain.download(inspected), "record shared-device readback");
    if (chain.dependency_count() < 3) {
        std::cerr << "compute/raster resource dependencies were not tracked\n";
        return 1;
    }
    require(require(compute.submit(std::move(chain)), "submit compute/raster chain").wait(),
            "wait compute/raster chain");
    auto shared_pixel = require(readback.wait(), "read compute/raster chain")[0];
    if (std::abs(shared_pixel[0] - 0.1f) > 0.02f || std::abs(shared_pixel[1] - 0.7f) > 0.02f ||
        std::abs(shared_pixel[2] - 0.3f) > 0.02f || image.binding().texture->native_handle() != native_image) {
        std::cerr << "compute/raster interop failed or recreated its resource\n";
        return 1;
    }

    auto other_device = require(make_device(), "create foreign graphics device");
    auto foreign_target = other_device.create_render_target(32, 32);
    RenderEncoder foreign;
    require(foreign.begin_pass(foreign_target), "begin foreign-device diagnostic");
    require(foreign.draw_indexed(textured_pipeline.bind(vertex_buffer, index_buffer,
        ResourceSet<EmptyResources>{}, bind_resources<TexturedResources>(
            graphics::bind<"image">(image), graphics::bind<"linear_sampler">(sampler))), 3),
        "record foreign-device diagnostic");
    require(foreign.end_pass(), "end foreign-device diagnostic");
    auto foreign_submit = device.submit(std::move(foreign));
    if (foreign_submit || foreign_submit.error().code != ErrorCode::invalid_binding) {
        std::cerr << "foreign render target was not rejected\n";
        return 1;
    }

    std::cout << "Runes indexed triangle passed on " << device.name() << ".\n";
    return 0;
}
