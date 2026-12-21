#include "../common/recording.hpp"
#ifdef RUNES_TEST_MSL_GRAPHICS
#include <runes/codegen/msl_graphics.hpp>
#endif
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_GRAPHICS
#include <runes/graphics.hpp>
#endif

#include <array>
#include <barrier>
#include <future>
#include <runes/runtime/diagnostics.hpp>
#include <chrono>
#include <thread>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

using namespace runes;
using namespace runes::dsl;

namespace {
void check(bool condition, const char *message) {
    if (!condition) { throw std::runtime_error{message}; }
}
// Completion makes GPU results visible; a backend worker may release the
// completed initialization submission's resource owners immediately afterward.
// Allow that cleanup while still rejecting capture environments that stay owned.
template<typename T> bool eventually_expired(const std::weak_ptr<T> &owner) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (!owner.expired() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    return owner.expired();
}
template<typename T> T require(std::expected<T, Error> result) {
    if (!result) { throw std::runtime_error{result.error().describe()}; }
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) { throw std::runtime_error{result.error().describe()}; }
}
void run(const runes::Device &device, BoundKernel kernel) {
    CommandEncoder commands;
    require(commands.dispatch(std::move(kernel), 1u));
    auto submission = require(device.submit(std::move(commands)));
    require(submission.wait());
}

template<typename Proxy>
concept CanWriteFloat = requires(const Proxy &proxy, const UInt &index) { proxy.write(index, 1.f); };
static_assert(!CanWriteFloat<BufferRead<float>>);
static_assert(CanWriteFloat<BufferWrite<float>>);
static_assert(runes::detail::binding_compatible_v<BufferWrite<float>, const Buffer<float> &>);

void compute_captures(const runes::Device &device) {
    auto buffer = device.create_buffer<float>(1);
    require(buffer.upload_at(0, 3.f));
    const auto original = buffer;
    Kernel1D fixed = [&] {
        auto before = buffer->read(0u);
        buffer->write(0u, before + 1.f);
        // Reads are snapshots even if the referenced resource changes later.
        buffer->write(0u, before + before);
    };
    check(!fixed.build_error(), "buffer capture did not record");
    check(runes::tests::bindings(fixed).size() == 1, "read/write capture was not deduplicated");
    check(runes::tests::bindings(fixed)[0].descriptor.access == runes::ResourceAccess::read_write,
          "deduplicated capture did not merge read/write access");
    buffer = device.create_buffer<float>(1);
    require(buffer.upload_at(0, 99.f));
    auto fixed_pipeline = require(device.compile(fixed));
    run(device, fixed_pipeline());
    check(require(original.download_at(0)) == 6.f && require(buffer.download_at(0)) == 99.f,
          "capture identity changed when the host handle was rebound");

    auto output = device.create_buffer<float>(1);
    auto uniform = device.create_uniform(4.f);
    Callable<float(BufferRead<float>)> load = [](BufferRead<float> values) {
        return values->read(0u);
    };
    Callable<float()> inner = [original, uniform, load] { return load(original) + uniform->value(); };
    Callable<float()> outer = [inner] { return inner() + inner(); };
    Kernel1D nested = [outer](BufferWrite<float> destination) { destination.write(UInt{0u}, outer()); };
    check(!nested.build_error(), "nested resource Callable failed");
    check(runes::tests::bindings(nested).size() == 2 && runes::tests::executable(nested).parameters.size() == 3,
          "nested capture did not propagate or deduplicate at the entry");
    for (const auto &capture : runes::tests::bindings(nested)) {
        check(capture.parameter_index > 0u, "implicit capture precedes an explicit parameter");
        check(capture.descriptor.access == runes::ResourceAccess::read, "read-only capture gained write access");
    }
    auto nested_pipeline = require(device.compile(nested));
    require(uniform.update(7.f));
    run(device, nested_pipeline(output));
    check(require(output.download_at(0)) == 26.f, "nested captured bindings or live uniform contents are incorrect");

    // Identical generated code with different capture identities must stay isolated,
    // including when a native backend returns the same cached PipelineImpl.
    auto make_increment = [&](Buffer<float> target) {
        return device.compile(Kernel1D{[target] { target->write(0u, target->read(0u) + 1.f); }});
    };
    auto a = device.create_buffer<float>(1);
    auto b = device.create_buffer<float>(1);
    require(a.upload_at(0, 10.f));
    require(b.upload_at(0, 20.f));
    auto pa = require(make_increment(a)); auto pb = require(make_increment(b));
    run(device, pa()); run(device, pb()); run(device, pa());
    check(require(a.download_at(0)) == 12.f && require(b.download_at(0)) == 21.f,
          "pipeline cache reused another compilation's capture environment");

    std::weak_ptr<runes::rhi::BufferState> first_owner, second_owner;
    auto owned_pipeline = [&](auto &weak) {
        auto resource = device.create_buffer<float>(1);
        weak = resource.state();
        return require(make_increment(resource));
    };
    auto first_pipeline = std::optional{owned_pipeline(first_owner)};
    auto second_pipeline = std::optional{owned_pipeline(second_owner)};
    check(!first_owner.expired() && !second_owner.expired(), "pipelines lost their captured owners");
    first_pipeline.reset();
    check(eventually_expired(first_owner) && !second_owner.expired(),
          "cached native code retained or conflated per-pipeline resource ownership");
    second_pipeline.reset();
    check(eventually_expired(second_owner), "destroyed pipeline leaked its capture environment");

    std::weak_ptr<runes::rhi::BufferState> lifetime;
    {
        auto owning_pipeline = [&] {
            auto temporary = device.create_buffer<float>(1);
            require(temporary.upload_at(0, 5.f));
            lifetime = temporary.state();
            return require(make_increment(temporary));
        }();
        check(!lifetime.expired(), "compiled pipeline did not retain captured resources");
        run(device, owning_pipeline());
        auto bytes = require(runes::rhi::download_buffer(lifetime.lock(), 0, sizeof(float)));
        float result{}; std::memcpy(&result, bytes.data(), sizeof(result));
        check(result == 6.f, "captured resource did not survive its original handle");
    }

    auto counter = device.create_buffer<std::uint32_t>(1);
    require(counter.upload_at(0, 2u));
    Kernel1D atomic = [counter] {
        auto old = counter->atomic_fetch_add(0u, 3u);
        counter->write(0u, old + old);
    };
    run(device, require(device.compile(atomic))());
    check(require(counter.download_at(0)) == 4u, "atomic return was evaluated more than once");

    auto texture = device.create_texture2d(1u, 1u);
    const std::array<float4, 1> pixels{{{1.f, 2.f, 3.f, 4.f}}};
    require(texture.upload(pixels));
    auto sampler = device.create_sampler();
    auto colors = device.create_buffer<float4>(1);
    Callable<float4(TextureRead<float4>, SamplerRef)> sample =
        [](TextureRead<float4> image, SamplerRef filtering) {
            return image.sample_level(filtering, Float2{float2{0.5f, 0.5f}}, 0.f);
        };
    Kernel1D image_kernel = [texture, sampler, sample](BufferWrite<float4> result) {
        result.write(UInt{0u}, sample(texture, sampler));
    };
    check(runes::tests::bindings(image_kernel).size() == 2, "texture/sampler arguments were not captured");
    run(device, require(device.compile(image_kernel))(colors));
    check(require(colors.download_at(0))[0] == 1.f, "captured texture sampling failed");

    auto dimensions = device.create_buffer<std::uint32_t>(3);
    Kernel1D extent = [dimensions, texture] {
        auto size = texture->size();
        dimensions->write(0u, dimensions->size());
        dimensions->write(1u, size.x);
        dimensions->write(2u, size.y);
    };
    run(device, require(device.compile(extent))());
    check(require(dimensions.download()) == std::vector<std::uint32_t>{3u, 1u, 1u},
          "captured buffer/texture device sizes are incorrect");
    Kernel1D replace_pixel = [texture, colors] {
        auto before = texture->read(uint2{0,0});
        texture->write(uint2{0,0}, float4{4.f, 3.f, 2.f, 1.f});
        colors->write(0u, before);
    };
    run(device, require(device.compile(replace_pixel))());
    check(require(colors.download_at(0))[0] == 1.f && require(texture.download())[0][0] == 4.f,
          "captured texture write/read failed or its read was not a snapshot");
    Kernel1D direct_sample = [texture, sampler, colors] {
        colors->write(0u, texture->sample_level(sampler, float2{0.5f, 0.5f}, 0.f));
    };
    run(device, require(device.compile(direct_sample))());
    check(require(colors.download_at(0))[0] == 4.f, "runtime arrow captured sampling failed");
}

void rejected_captures(const runes::Device &device) {
    auto buffer = device.create_buffer<float>(1);
    auto image = device.create_texture2d(2,3);
    Kernel1D metadata = [buffer, image] {
        check(buffer.size() == 1 && !buffer.empty() && image.width() == 2 && image.height() == 3,
              "host allocation metadata is unavailable while recording");
    };
    check(!metadata.build_error() && runes::tests::bindings(metadata).empty(),
          "host metadata unnecessarily captured a resource");
    Kernel1D host_read = [buffer] { (void)buffer.download_at(0); };
    check(host_read.build_error() && host_read.build_error()->code == ErrorCode::invalid_binding,
          "host resource content access was allowed while recording");
    Kernel1D empty = [missing = Buffer<float>{}] { (void)missing->read(0u); };
    check(empty.build_error() && empty.build_error()->code == ErrorCode::invalid_binding,
          "empty capture was accepted");
    bool outside_rejected = false;
    try { (void)buffer->read(0u); } catch (const dsl::detail::BuildFailure &) { outside_rejected = true; }
    check(outside_rejected, "device resource operation was allowed outside recording");

    auto other = interpreter::create_device();
    auto foreign = other.create_buffer<float>(1);
    Callable<float()> callee = [foreign] { return foreign->read(0u); };
    Kernel1D kernel = [callee](BufferWrite<float> out) { out.write(UInt{0u}, callee()); };
    auto compiled = device.compile(kernel);
    check(!compiled && compiled.error().code == ErrorCode::invalid_binding,
          "nested capture from another device was accepted");

    std::optional<BufferRead<float>> escaped;
    Kernel1D first = [&escaped](BufferRead<float> input) { escaped = input; };
    Kernel1D second = [&escaped] { (void)escaped->read(0u); };
    check(!first.build_error() && second.build_error() &&
              second.build_error()->code == ErrorCode::invalid_program,
          "resource proxy escaped into another recording context");
    // Retaining the first IR does not make its proxy usable under a new builder
    // even when both builders occupy exactly the same stack address.
    alignas(dsl::detail::Recorder) std::byte storage[sizeof(dsl::detail::Recorder)];
    auto body1 = std::make_shared<ast::Function>();
    auto *builder1 = std::construct_at(reinterpret_cast<dsl::detail::Recorder *>(storage), body1);
    auto proxy = BufferRead<float>{*builder1, 0u, std::in_place};
    std::destroy_at(builder1);
    auto body2 = std::make_shared<ast::Function>();
    auto *builder2 = std::construct_at(reinterpret_cast<dsl::detail::Recorder *>(storage), body2);
    bool reused_rejected = false;
    {
        dsl::detail::RecorderScope scope{*builder2};
        try { (void)proxy.parameter(); } catch (const dsl::detail::BuildFailure &) { reused_rejected = true; }
    }
    std::destroy_at(builder2);
    check(reused_rejected, "resource proxy accepted a reused builder address");
}

#ifdef RUNES_TEST_GRAPHICS
class RecordingGraphics final : public graphics::GraphicsDeviceImpl {
    std::shared_ptr<runes::rhi::DeviceImpl> _device;
    std::shared_ptr<graphics::RenderPipelineImpl> _cached;

  public:
    std::vector<graphics::DrawCommand> draws;
    std::size_t cache_hits{0};
    explicit RecordingGraphics(const runes::Device &device) : _device{device.implementation()} {}
    std::string name() const override { return "capture recording device"; }
    std::shared_ptr<runes::rhi::DeviceImpl> device() const override { return _device; }
    std::expected<std::shared_ptr<graphics::RenderPipelineImpl>, Error>
    compile(const graphics::RasterCompileRequest &request) override {
        auto vertex = request.vertex->function, fragment = request.fragment->function;
        auto layout = request.layout;
        auto descriptor = request.descriptor;
        if (_cached && ir::stable_hash(*_cached->vertex) == ir::stable_hash(*vertex) &&
            ir::stable_hash(*_cached->fragment) == ir::stable_hash(*fragment)) {
            ++cache_hits; return _cached;
        }
        _cached = std::make_shared<graphics::RenderPipelineImpl>(request);
        _cached->owner = _device; _cached->device_id = _device->device_id();
        _cached->layout = std::move(layout); _cached->descriptor = descriptor;
        return _cached;
    }
    std::expected<std::shared_ptr<runes::rhi::ExtensionCommand>, Error> encode(graphics::RenderPassCommand command) override {
        for (auto &draw : command.draws) draws.push_back(std::move(draw));
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "recording-only graphics device"});
    }
};

void graphics_captures(const runes::Device &compute) {
    using namespace runes::graphics;
    auto backend = std::make_shared<RecordingGraphics>(compute);
    graphics::Device device{backend};
    using Inputs = StageIO<Attribute<"position", float4, 0>>;
    using Positions = StageIO<Position>;
    using Colors = StageIO<Color<0, float4>>;
    using Resources = ResourceContract<Resource<"tint", Uniform<float4>>>;
    auto vertex = make_vertex_shader<Inputs, Positions>(
        [](VertexInput<Inputs> input, VertexOutput<Positions> output) {
            static_assert(std::same_as<decltype(input.get<0>()), Float4>);
            static_assert(std::same_as<decltype(input.vertex_id()), UInt>);
            static_assert(std::same_as<decltype(input.instance_id()), UInt>);
            Var<float4> position = input.get<0>();
            auto copied_position = position.load();
            position.store(float4{});
            output.position(copied_position);
        });
    auto a = device.create_buffer<float4>(1); auto b = device.create_buffer<float4>(1);
    auto tint = device.create_uniform(float4{1.f, 1.f, 1.f, 1.f});
    auto make_fragment = [](Buffer<float4> colors) {
        Callable<float4()> read = [colors] { return colors->read(0u); };
        return make_fragment_shader<EmptyIO, Colors, Resources>(
            [read](FragmentInput<EmptyIO>, FragmentOutput<Colors> out,
                   graphics::detail::ShaderResources<Resources> resources) {
                out.color(read() + resources.get<"tint">().value());
            });
    };
    auto fa = make_fragment(a); auto fb = make_fragment(b);
    check(!fa.build_error() && runes::tests::bindings(fa).size() == 1 &&
              runes::tests::bindings(fa)[0].parameter_index == 1u,
          "graphics Callable capture did not follow its explicit ResourceContract");
    VertexLayout layout{sizeof(float4)}; layout.attribute<float4>(0, 0);
#ifdef RUNES_TEST_MSL_GRAPHICS
    const auto msl =
        require(codegen::compile_graphics_msl(runes::tests::executable(vertex), runes::tests::executable(fa), layout));
    check(!msl.source.empty() && msl.fragment_bindings.parameters.size() == 2,
          "graphics MSL lost an explicit or captured resource binding");
#endif
    auto pa = require(device.compile<float4>(vertex, fa, layout));
    auto pb = require(device.compile<float4>(vertex, fb, layout));
    check(backend->cache_hits == 1, "graphics capture cache test did not reuse its native pipeline");
    const std::array<float4, 3> positions{{{-1,-1,0,1}, {1,-1,0,1}, {0,1,0,1}}};
    const std::array<std::uint16_t, 3> index_data{0,1,2};
    auto vertices = device.create_vertex_buffer<float4>(positions);
    auto indices = device.create_index_buffer<std::uint16_t>(index_data);
    auto target = device.create_render_target(4,4);
    auto encode = [&](const auto &pipeline) {
        RenderEncoder render; require(render.begin_pass(target));
        require(render.draw_indexed(pipeline.bind(vertices, indices, ResourceSet<EmptyResources>{},
            bind_resources<Resources>(bind<"tint">(tint))), 3));
        require(render.end_pass()); CommandEncoder commands;
        auto result = device.append(commands, std::move(render));
        check(!result && result.error().code == ErrorCode::unsupported, "recording device unexpectedly executed a draw");
    };
    encode(pa); encode(pb);
    check(backend->draws.size() == 2 &&
          backend->draws[0].fragment_resources[0].buffer == tint.binding().buffer &&
          backend->draws[0].fragment_resources[1].buffer == a.state() &&
          backend->draws[1].fragment_resources[1].buffer == b.state(),
          "graphics explicit/captured bindings were reordered or shared across cached pipelines");
    auto feedback = make_fragment_shader<EmptyIO, Colors>(
        [image = target.texture()](FragmentInput<EmptyIO>, FragmentOutput<Colors> out) {
            out.color(image->read(uint2{0,0}));
        });
    auto feedback_pipeline = require(device.compile<float4>(vertex, feedback, layout));
    RenderEncoder render; require(render.begin_pass(target));
    auto invalid = render.draw_indexed(feedback_pipeline.bind(vertices, indices), 3);
    check(!invalid && invalid.error().code == ErrorCode::invalid_control_flow,
          "captured render-target feedback bypassed graphics validation");
}

// These tests use the real graphics extension on the selected native device.
// The recording-only device above remains useful in portable builds.
void native_graphics_captures(const runes::Device &compute) {
    using namespace runes::graphics;
    auto device = require(graphics::create_device(compute));
    using Inputs = StageIO<Attribute<"seed", float4, 0>>;
    using Outputs = StageIO<Position, Varying<"factor", float4, 0>>;
    using Interpolated = StageIO<Varying<"factor", float4, 0>>;
    using Colors = StageIO<Color<0, float4>>;
    using Resources = ResourceContract<Resource<"gain", Uniform<float4>>>;
    const std::array<float4, 3> triangle{{{-0.8f,-0.8f,0,1}, {0.8f,-0.8f,0,1}, {0,0.8f,0,1}}};
    auto vertex = [&] {
        auto positions = require(device.create_buffer<float4>(triangle));
        Callable<float4(std::uint32_t)> fetch = [positions](UInt index) {
            return positions->read(index);
        };
        // The Callable retains positions even after this allocation handle and
        // the Callable host object are destroyed at the end of this factory.
        return make_vertex_shader<Inputs, Outputs>(
            [fetch](VertexInput<Inputs> input, VertexOutput<Outputs> output) {
                static_assert(std::same_as<decltype(input.get<0>()), Float4>);
                Var<float4> seed = input.get<0>();
                auto original_seed = seed.load();
                seed.store(float4{4,4,0,0});
                output.position(fetch(input.vertex_id()) + original_seed);
                output.set<0>(float4{1,1,1,1});
            });
    }();
    check(!vertex.build_error() && runes::tests::bindings(vertex).size() == 1,
          "native vertex Callable resource capture failed to record");
    VertexLayout layout{sizeof(float4)}; layout.attribute<float4>(0, 0);
    auto make_pipeline = [&](float4 pixel) {
        auto image = device.create_texture2d(1,1);
        const std::array<float4, 1> pixels{pixel}; require(image.upload(pixels));
        auto sampler = device.create_sampler();
        auto multiplier = device.create_uniform(float4{2,2,2,2});
        Callable<float4()> sample = [image, sampler] {
            return image->sample_level(sampler, float2{0.5f,0.5f}, 0.f);
        };
        Callable<float4()> shade = [sample, multiplier] { return sample() * multiplier->value(); };
        auto fragment = make_fragment_shader<Interpolated, Colors, Resources>(
            [shade](FragmentInput<Interpolated> input, FragmentOutput<Colors> output,
                    graphics::detail::ShaderResources<Resources> resources) {
                static_assert(std::same_as<decltype(input.get<0>()), Float4>);
                Var<float4> factor = input.get<0>();
                auto original_factor = factor.load();
                factor.store(float4{});
                output.color(shade() * resources.get<"gain">().value() * original_factor);
            });
        check(!fragment.build_error() && runes::tests::bindings(fragment).size() == 3,
              "native fragment nested Callable captures failed to record");
#ifdef RUNES_TEST_MSL_GRAPHICS
        const auto msl = require(codegen::compile_graphics_msl(runes::tests::executable(vertex),
                                                               runes::tests::executable(fragment), layout));
        check(!msl.source.empty() && msl.vertex_bindings.parameters.size() == 1 &&
              msl.fragment_bindings.parameters.size() == 4,
              "graphics MSL lost transitive captures or the explicit ResourceContract");
#endif
        return require(device.compile<float4>(vertex, fragment, layout));
    };
    const float4 color_a{0.2f,0.4f,0.6f,1.f}, color_b{0.8f,0.1f,0.3f,1.f};
    auto first = make_pipeline(color_a);
    auto second = make_pipeline(color_b);
    auto gain = device.create_uniform(float4{0.5f,0.5f,0.5f,0.5f});
    const std::array<float4, 3> seeds{};
    const std::array<std::uint16_t, 3> index_data{0,1,2};
    auto vertices = device.create_vertex_buffer<float4>(seeds);
    auto indices = device.create_index_buffer<std::uint16_t>(index_data);
    auto target = device.create_render_target(32,32);
    auto draw = [&](const auto &pipeline, const float4 &expected) {
        RenderEncoder render;
        require(render.begin_pass(target));
        require(render.draw_indexed(pipeline.bind(vertices, indices, ResourceSet<EmptyResources>{},
            bind_resources<Resources>(bind<"gain">(gain))), 3));
        require(render.end_pass());
        auto submission = require(device.submit(std::move(render))); require(submission.wait());
        auto pixels = require(target.download());
        const auto &center = pixels[16 * 32 + 16];
        const auto &corner = pixels[1 * 32 + 1];
        for (std::size_t channel = 0; channel < 4; ++channel) {
            check(std::abs(center[channel] - expected[channel]) < 0.02f,
                  "native captured vertex/fragment resources produced an incorrect center pixel");
        }
        check(std::abs(corner[0]) < 1e-6f && std::abs(corner[1]) < 1e-6f &&
              std::abs(corner[2]) < 1e-6f, "native captured triangle overwrote the clear region");
    };
    // Identical shader code and distinct fixed captures must remain independent
    // through native caches, and resources survive the factory's host handles.
    draw(first, color_a); draw(second, color_b); draw(first, color_a);
}
#endif
void concurrent_recording(const Device &device) {
    Kernel1D code = [](BufferWrite<unsigned> out) { out.write(0u, 217u); };
    auto kernel = require(Kernel::create(code.recording()));
    std::array<std::future<CompilationDiagnostics>, 8> jobs;
    std::barrier start{static_cast<std::ptrdiff_t>(jobs.size())};
    for (auto &job : jobs)
        job = std::async(std::launch::async, [&] {
            CompilationDiagnostics d;
            start.arrive_and_wait();
            require(device.compile(kernel, {.diagnostics = &d}));
            return d;
        });
    unsigned preparations{}, native_builds{}, jit_builds{};
    for (auto &job : jobs) {
        const auto d = job.get();
        preparations += !d.preparation_cache_hit;
        native_builds += d.backend_cache_lookup && !d.backend_cache_hit;
        jit_builds += d.cpu_program_cache_hit == false;
    }
    check(preparations == 1, "a concurrent recording produced multiple preparations");
    if (device.implementation()->kind() == rhi::BackendKind::vulkan ||
        device.implementation()->kind() == rhi::BackendKind::metal)
        check(native_builds == 1, "a concurrent recording produced multiple GPU programs");
    if (device.implementation()->kind() == rhi::BackendKind::cpu) {
        check(jit_builds == 1, "a concurrent recording produced multiple CPU JIT objects");
        for (unsigned i = 0; i < 16; ++i) {
            CompilationDiagnostics d;
            // Cross the typed / dynamic boundary after all wrappers are released.
            require(device.compile(code, {.diagnostics = &d}));
            check(d.preparation_cache_hit && d.cpu_program_cache_hit == true && d.artifact_bytes.value_or(0),
                  "concurrent first use left incompatible JIT identities");
        }
    }
}

void mutable_recordings(const Device &device) {
    const auto run = [&](const dsl::Function &input) {
        auto out = device.create_buffer<unsigned>(1);
        auto pipeline = require(device.compile(require(Kernel::create(input))));
        CommandEncoder commands;
        const std::array args{out.binding()};
        require(commands.dispatch(require(pipeline.bind(args)), 1u));
        require(require(device.submit(std::move(commands))).wait());
        return require(out.download_at(0));
    };
    Kernel1D literal = [](BufferWrite<unsigned> out) { out.write(0u, 7u); };
    auto tree = std::make_shared<ast::Function>(*literal.ast_ptr());
    dsl::Function external{tree, literal.recording().bindings};
    check(run(external) == 7u, "external AST fixture failed");
    for (auto &node : tree->nodes)
        if (node.kind == ast::ExpressionKind::constant && node.immediate[0] == 7u)
            node.immediate[0] = 9u;
    check(run(external) == 9u, "changed AST reused its old constant");

    const auto a = require(device.create_immutable_buffer<unsigned>(std::array{1u}));
    const auto b = require(device.create_immutable_buffer<unsigned>(std::array{2u}));
    const auto c = require(device.create_immutable_buffer<unsigned>(std::array{3u}));
    Kernel1D read = [a, b, c](BufferWrite<unsigned> output) {
        auto x = a->read(0u);
        auto y = b->read(0u);
        auto z = c->read(0u);
        output.write(0u, x + 2u * y + 4u * z);
    };
    auto table = std::make_shared<dsl::FunctionBindings>(*read.recording().bindings);
    const dsl::Function rebound{read.ast_ptr(), table};
    const auto third = table->captures.at(2);
    table->captures[2] = table->captures[0];
    check(run(rebound) == 9u, "A B A capture fixture failed");
    // Same deduplicated resources, different parameter mapping.
    table->captures[2] = table->captures[1];
    check(run(rebound) == 13u, "A B B reused the A B A parameter mapping");
    // Same mapping, different immutable contents.
    table->captures[1] = table->captures[2] = third;
    check(run(rebound) == 19u, "A C C reused the A B B immutable facts");
}

void public_validation_boundaries() {
    auto source = std::make_shared<ast::Function>();
    ast::FunctionBuilder builder{source};
    const auto id = builder.literal(type_of<unsigned>(), {7});
    auto bindings = std::make_shared<dsl::FunctionBindings>();
    auto kernel = require(Kernel::create(dsl::Function{source, bindings}));
    auto device = interpreter::create_device();
    require(device.compile(kernel));
    // A caller retaining a mutable construction handle must not turn an earlier
    // successful validation into a persistent certificate for later API calls.
    source->node(id).id = 99;
    check(!device.compile(kernel), "preparation hit accepted a changed, invalid AST");
    const auto expected = ast::validate(*source);
    check(!expected, "malformed AST fixture was accepted");
    const auto runtime = Kernel::create(dsl::Function{source, bindings});
    const auto description = ir::describe_entry(source);
    const auto lowered = ir::lower_entry(source);
    for (const auto *error : {runtime ? nullptr : &runtime.error(),
                              description ? nullptr : &description.error(),
                              lowered ? nullptr : &lowered.error()})
        check(error && error->code == expected.error().code && error->message == expected.error().message,
              "public preparation reused validation across calls");
    bool rejected = false;
    try { (void)kernel.ir_ptr(); }
    catch (const ast::BuildFailure &error) {
        rejected = error.error().code == expected.error().code && error.error().message == expected.error().message;
    }
    check(rejected, "lazy lowering skipped its public AST validation");
    source->node(id).id = id;
    check(bool(ir::validate(*kernel.ir_ptr())), "failed lazy validation poisoned the expansion retry");
}

void published_recordings() {
    using Recorder = dsl::detail::Recorder;
    static_assert(std::same_as<decltype(std::declval<Recorder &>().function()), const ast::Function &>);
    static_assert(
        std::same_as<decltype(std::declval<Recorder &>().function_ptr()), std::shared_ptr<const ast::Function>>);
    static_assert(!std::is_convertible_v<Recorder *, ast::FunctionBuilder *>);
    static_assert(!std::is_copy_constructible_v<Recorder> && !std::is_move_constructible_v<Recorder>);
    static_assert(!std::is_copy_assignable_v<Recorder> && !std::is_move_assignable_v<Recorder>);
    Recorder owned;
    const auto construction = owned.function_ptr();
    const auto id = owned.literal(type_of<unsigned>(), {7});
    require(owned.finish());
    const auto recording = owned.recording();
    require(owned.finish());
    check(owned.recording().ast == recording.ast && construction != recording.ast &&
              recording.ast->node(id).immediate[0] == 7,
          "publication did not consume its private construction storage exactly once");
    const auto expected_hash = ast::stable_hash(*recording.ast);
    auto kernel = require(Kernel::create(recording));
    check(bool(ir::validate(*kernel.ir_ptr())), "published AST could not be lowered");
    // Every way of copying a published AST into mutable storage loses its
    // validation proof, including assignment and a subsequent move.
    for (unsigned operation = 0; operation != 4; ++operation) {
        auto copy = std::make_shared<ast::Function>(*recording.ast);
        if (operation == 1) *copy = *recording.ast;
        if (operation == 2) copy = std::make_shared<ast::Function>(std::move(*copy));
        if (operation == 3) {
            ast::Function other = *recording.ast;
            *copy = std::move(other);
        }
        copy->node(id).id = 99;
        check(!ast::validate(*copy) && !Kernel::create({copy, recording.bindings}) && !ir::describe_entry(copy) &&
                  !ir::lower_entry(copy),
              "mutable AST copy retained a publication proof");
    }
    check(ast::stable_hash(*recording.ast) == expected_hash && bool(ast::validate(*recording.ast)),
          "mutable copies changed their published source");

    auto child = std::make_shared<ast::Function>();
    ast::FunctionBuilder child_builder{child};
    child_builder.set_callable({type_of<unsigned>()});
    const auto value = child_builder.literal(type_of<unsigned>(), {3});
    child_builder.return_values({value});
    Recorder parent;
    (void)parent.call({child, std::make_shared<const FunctionBindings>()}, {});
    require(parent.finish());
    const auto parent_recording = parent.recording();
    auto delayed = require(Kernel::create(parent_recording));
    auto device = interpreter::create_device();
    require(device.compile(delayed));
    child->node(value).id = 99;
    check(!device.compile(delayed), "a published root hid an invalid external callee");
    check(!ast::validate(*parent_recording.ast) && !Kernel::create(parent_recording) &&
              !ir::describe_entry(parent_recording.ast) && !ir::lower_entry(parent_recording.ast),
          "published root trusted a mutable external callee");
    bool rejected = false;
    try {
        (void)delayed.ir_ptr();
    } catch (const ast::BuildFailure &) {
        rejected = true;
    }
    check(rejected, "lazy lowering trusted a mutable external callee");
    child->node(value).id = value;
    check(bool(ir::validate(*delayed.ir_ptr())), "failed callee validation prevented a lazy retry");

    // A sealed callable still requires entry-context uniformity checks.
    Callable<void()> collective = [] { Recorder::current().barrier({}); };
    check(!collective.build_error(), "barrier callable failed to record");
    Recorder divergent;
    const auto lane = divergent.builtin(ast::ExpressionKind::thread_id, 0);
    const auto zero = divergent.literal(type_of<unsigned>(), {});
    const auto condition = divergent.binary(BinaryOp::equal, lane, zero, type_of<bool>());
    const auto arm = divergent.create_block();
    divergent.append_statement({.kind = ast::StatementKind::if_, .operands = {condition}, .body = arm});
    divergent.push_block(arm);
    (void)divergent.call(collective.recording(), {});
    divergent.pop_block();
    const auto invalid = divergent.finish();
    check(!invalid && invalid.error().code == ErrorCode::divergent_barrier,
          "callee publication bypassed entry-context synchronization validation");

    Callable<unsigned()> nested = [] { return UInt{1u}; };
    for (unsigned depth = 1; depth <= 64; ++depth) {
        nested = Callable<unsigned()>{[nested] { return nested(); }};
        check(!nested.build_error(), "published call chain rejected the supported depth");
    }
    Kernel1D too_deep = [nested] { (void)nested(); };
    check(too_deep.build_error() && too_deep.build_error()->code == ErrorCode::invalid_program,
          "callee publication bypassed the entry call-depth limit");
}

void bound_ast_instances(Device &device) {
    auto left = require(device.create_buffer<unsigned>(std::array{7u}));
    auto right = require(device.create_buffer<unsigned>(std::array{11u}));
    const auto type = type_of<unsigned>();
    auto child = std::make_shared<ast::Function>();
    ast::FunctionBuilder cb{child};
    cb.set_callable({type});
    const auto child_capture = cb.add_capture({"value", ParameterKind::buffer, type, ResourceAccess::read});
    cb.return_values({cb.buffer_read(child_capture, cb.literal(type, {}), type, {})});
    auto source = std::make_shared<ast::Function>();
    ast::FunctionBuilder root{source};
    // Deliberately interleave a capture and an explicit argument. Runtime owns
    // the executable ordering and must remap every scalar resource operation.
    const auto first = root.add_capture({"first", ParameterKind::buffer, type, ResourceAccess::read});
    const auto output_parameter = static_cast<unsigned>(source->parameters.size());
    source->parameters.push_back({"output", ParameterKind::buffer, type, ResourceAccess::write});
    const auto second = root.add_capture({"second", ParameterKind::buffer, type, ResourceAccess::read});
    const auto a = root.call(child, {}, {first})[0], b = root.call(child, {}, {second})[0];
    root.buffer_write(output_parameter, root.literal(type, {}), root.binary(BinaryOp::add, a, b, type), {});
    const auto hash = ast::stable_hash(*source);
    for (bool alias : {false, true}) {
        auto first_bindings = std::make_shared<dsl::FunctionBindings>();
        auto second_bindings = std::make_shared<dsl::FunctionBindings>();
        first_bindings->captures.emplace_back(left.state(), device.id());
        second_bindings->captures.emplace_back(alias ? left.state() : right.state(), device.id());
        auto bindings = std::make_shared<dsl::FunctionBindings>();
        bindings->captures = {first_bindings->captures[0], second_bindings->captures[0]};
        bindings->calls = {first_bindings, second_bindings};
        auto kernel = require(Kernel::create(dsl::Function{source, bindings}));
        check(kernel.parameter_count() == 1 && kernel.captures().size() == (alias ? 1u : 2u),
              "Runtime did not deduplicate capture identities across function instances");
        auto output = device.create_buffer<unsigned>(1);
        const auto pipeline = require(device.compile(kernel));
        const std::array arguments{output.binding()};
        CommandEncoder commands;
        require(commands.dispatch(require(pipeline.bind(arguments)), 1u));
        require(require(device.submit(std::move(commands))).wait());
        check(require(output.download_at(0)) == (alias ? 14u : 18u),
              "shared AST definition confused separate binding instances");
        check(ast::stable_hash(*source) == hash, "resource identity entered the AST hash");
        auto malformed = std::make_shared<dsl::FunctionBindings>(*bindings);
        auto unrelated = std::make_shared<dsl::FunctionBindings>();
        unrelated->captures.emplace_back(device.create_buffer<unsigned>(1).state(), device.id());
        malformed->calls[0] = unrelated;
        check(!Kernel::create(dsl::Function{source, malformed}),
              "Runtime accepted a child binding inconsistent with its symbolic parent slot");
        malformed = std::make_shared<dsl::FunctionBindings>(*bindings);
        malformed->captures[0] = ResourceLease{std::make_shared<ResourceLifetime>(), device.id()};
        check(!Kernel::create(dsl::Function{source, malformed}),
              "Runtime accepted an opaque lease that was not a Runtime resource");
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        const auto backend = argc > 1 ? std::string_view{argv[1]} : std::string_view{};
        auto selected = tests::create_device(backend);
        if (!selected) {
            std::cerr << selected.error().describe() << '\n';
            return selected.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        auto device = std::move(*selected);
        compute_captures(device);
        bound_ast_instances(device);
        concurrent_recording(device);
        mutable_recordings(device);
        public_validation_boundaries();
        published_recordings();
        rejected_captures(device);
#ifdef RUNES_TEST_GRAPHICS
        graphics_captures(device);
        if (backend == "--metal" || backend == "--vulkan") {
            native_graphics_captures(device);
        } else if (backend == "--cpu") {
            auto raster = graphics::create_device(device);
            check(!raster && raster.error().code == ErrorCode::unsupported,
                  "CPU unexpectedly provided a native raster extension");
        }
#endif
        std::cout << "capture contracts passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
