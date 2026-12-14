#include "../common/recording.hpp"
#ifdef RUNES_TEST_MSL_GRAPHICS
#include <runes/codegen/msl_graphics.hpp>
#endif
#include <runes/graphics.hpp>
#include "immutable_bindings.hpp"
#include <runes/backends/interpreter.hpp>
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace runes;
using namespace runes::graphics;

struct alignas(64) PaddedVertex {
    float2 uv;
    float4 position;
    float weight;
};
struct Interpolated {
    float2 uv;
    float weight;
};
RUNES_STRUCT(PaddedVertex, position, weight, uv);
RUNES_STRUCT(Interpolated, uv, weight);

namespace {

class RecordedPass final : public rhi::ExtensionCommand {
    RenderPassCommand _pass;
  public:
    explicit RecordedPass(RenderPassCommand pass) : _pass{std::move(pass)} {}
    std::vector<rhi::ResourceUsage> resource_usages() const override { return render_pass_resource_usages(_pass); }
    std::expected<void, Error> validate(DeviceId device) const override { return validate_render_pass(_pass, device); }
    std::expected<void, Error> encode(const rhi::NativeCommandContext &) const override { return {}; }
};
// Exercise portable recording with real host resource storage, without a GPU.
class RecordingDevice final : public graphics::GraphicsDeviceImpl {
    std::shared_ptr<runes::rhi::DeviceImpl> _device;

  public:
    std::shared_ptr<const compiler::PreparedEntry> last_vertex, last_fragment;
    VertexLayout last_layout{0};
    std::vector<RenderPassCommand> passes;
    explicit RecordingDevice(const runes::Device &device) : _device{device.implementation()} {}
    std::string name() const override { return "recording validation device"; }
    std::shared_ptr<runes::rhi::DeviceImpl> device() const override { return _device; }
    std::expected<std::shared_ptr<graphics::RenderPipelineImpl>, Error>
    compile(const graphics::RasterCompileRequest &request) override {
        last_vertex = request.vertex;
        last_fragment = request.fragment;
        last_layout = request.layout;
        auto vertex = request.vertex->function, fragment = request.fragment->function;
        auto layout = request.layout;
        auto descriptor = request.descriptor;
        auto pipeline = std::make_shared<graphics::RenderPipelineImpl>(request);
        pipeline->owner = _device;
        pipeline->device_id = _device->device_id();
        pipeline->layout = std::move(layout);
        pipeline->descriptor = descriptor;
        return pipeline;
    }
    std::expected<std::shared_ptr<runes::rhi::ExtensionCommand>, Error> encode(graphics::RenderPassCommand pass) override {
        passes.push_back(pass);
        return std::make_shared<RecordedPass>(std::move(pass));
    }
};

template<typename T>
T require(std::expected<T, Error> result) {
    if (!result) { throw std::runtime_error{result.error().describe()}; }
    return std::move(*result);
}

void require(std::expected<void, Error> result) {
    if (!result) { throw std::runtime_error{result.error().describe()}; }
}

void require_error(std::expected<void, Error> result, ErrorCode code, const char *message) {
    if (result || result.error().code != code) { throw std::runtime_error{message}; }
}

void structured_stages(const graphics::Device &device, const RecordingDevice &recorder) {
    using Tint = ResourceContract<Resource<"tint", Uniform<float4>>>;
    auto vs = vertex_shader<PaddedVertex, Interpolated>([](auto input, auto output) {
        output.position = input.position;
        output.uv = input.uv;
        output.weight = input.weight;
    });
    auto fs = fragment_shader<Interpolated, Tint>([](auto input, Resources<Tint> resources) {
        return dsl::make_float4(input.uv.x, input.uv.y, input.weight, 1.f) * resources.get<"tint">().value();
    });
    using Expected = StageIO<Attribute<"position", float4, 0>, Attribute<"weight", float, 1>, Attribute<"uv", float2, 2>>;
    static_assert(std::same_as<typename decltype(vs)::input_contract, Expected>);
    static_assert(std::same_as<typename decltype(fs)::input_contract,
                               StageIO<Varying<"uv", float2, 0>, Varying<"weight", float, 1>>>);
    auto pipeline = require(device.compile(vs, fs));
    static_assert(std::same_as<decltype(pipeline), RenderPipeline<PaddedVertex, EmptyResources, Tint>>);
    const auto &layout = recorder.last_layout;
    const auto attributes = layout.attributes();
    if (layout.stride() != sizeof(PaddedVertex) || attributes.size() != 3 ||
        attributes[0].offset != offsetof(PaddedVertex, position) ||
        attributes[1].offset != offsetof(PaddedVertex, weight) || attributes[2].offset != offsetof(PaddedVertex, uv))
        throw std::runtime_error{"derived layout ignored host padding or registration order"};
    require(graphics::validate_graphics_pipeline(vs.ir_function(), fs.ir_function(), layout));
    // The explicit layout overload remains usable with generated stage contracts.
    (void)require(device.compile<PaddedVertex>(vs, fs, vertex_layout<PaddedVertex>()));
}

void inspection_and_diagnostics() {
    const auto check_failure = [](const auto &shader) {
        if (!shader.build_error()) throw std::runtime_error{"missing shader build error"};
        const auto inspect = [&](auto operation) {
            try { operation(); }
            catch (const ast::BuildFailure &failure) {
                if (failure.error().message == shader.build_error()->message) return;
                throw std::runtime_error{"inspection replaced the shader error"};
            }
            throw std::runtime_error{"failed shader inspection did not report its error"};
        };
        inspect([&] { (void)shader.entry(); });
        inspect([&] { (void)shader.ir_ptr(); });
        inspect([&] { (void)shader.dump_ir(); });
    };
    check_failure(make_vertex_shader<EmptyIO, StageIO<Position>>([](auto, auto) {
        throw std::runtime_error{"vertex failure"};
    }));
    check_failure(make_fragment_shader<EmptyIO, StageIO<Color<>>>([](auto, auto) {
        throw std::runtime_error{"fragment failure"};
    }));
    // Supply known recorded phase costs: this checks accounting without a clock threshold.
    Kernel1D kernel = [] {};
    auto recording = kernel.recording();
    recording.diagnostics = {.recording_ms = 3., .validation_ms = 7.};
    auto entry = require(RecordedEntry::create(recording));
    const auto validation = entry.preparation_diagnostics().record_validation_ms;
    if (validation < 7.) throw std::runtime_error{"recorded validation cost was lost"};
    (void)entry.ir_ptr();
    const auto expanded = entry.preparation_diagnostics().record_validation_ms;
    (void)entry.ir_ptr();
    if (entry.preparation_diagnostics().recording_ms != 3. || expanded < validation ||
        entry.preparation_diagnostics().record_validation_ms != expanded)
        throw std::runtime_error{"lazy inspection lost or recounted recorded diagnostics"};
    const auto valid = make_vertex_shader<EmptyIO, StageIO<Position>>([](auto, auto out) {
        out.position(float4{0, 0, 0, 1});
    });
    if (valid.preparation_diagnostics().record_validation_ms < valid.recording().diagnostics.validation_ms)
        throw std::runtime_error{"shader diagnostics omit frontend validation"};
}

void unreachable_block() {
    // Collect only emitted declarations: unreachable statements may contain
    // operands that validation deliberately does not inspect.
    Kernel1D empty = [] {};
    auto unreachable = runes::tests::executable(empty);
    unreachable.blocks.push_back(ir::Block{
        .id = static_cast<ir::BlockId>(unreachable.blocks.size()),
        .statements = {
            ir::Statement{.kind = ir::StatementKind::expression,
                .operands = {0u, ir::invalid_node, ir::invalid_node, ir::invalid_node}},
            ir::Statement{.kind = ir::StatementKind::declare_local,
                .operands = {0u, ir::invalid_node, ir::invalid_node, ir::invalid_node}},
            ir::Statement{.kind = ir::StatementKind::for_,
                .operands = {0u, 0u, 0u, 0u}}}});
    require(ir::validate(unreachable));
#ifdef RUNES_TEST_MSL
    (void)require(codegen::compile_msl(unreachable));
#endif
}

#ifdef RUNES_TEST_MSL_GRAPHICS
void branch_condition_codegen() {
    const auto record = [](auto buffer) {
        Var<std::uint32_t> value = 1u, result = 0u;
        if_else(value.load() == 1u, [&] { result.store(1u); }, [&] { result.store(2u); });
        Var<bool> assigned = def(true);
        if_(assigned.load(), [&] { assigned.store(false); });
        for_(2u, [&](auto index) {
            Var<std::uint32_t> reset;
            result.store(result.load() + (reset.load()));
            reset.store(17u);
            if_(index == 0u, [&] { continue_(); });
            const auto previous = buffer.atomic_fetch_add(0u, 1u);
            result.store(result.load() + (previous));
        });
        return result.load();
    };
    const auto check_source = [](const ir::Function &function, std::string_view source) {
        std::vector<ir::NodeId> conditions;
        for (const auto &statement : function.block(function.entry_block).statements) {
            if (statement.kind == ir::StatementKind::if_) {
                conditions.push_back(statement.operands[0]);
            }
        }
        if (conditions.size() != 2u) { throw std::runtime_error{"missing recorded branch conditions"}; }
        // Both the single-use and assigned conditions retain their snapshots.
        for (auto condition : conditions) {
            const auto name = "v" + std::to_string(condition);
            if (!source.contains("bool " + name + "{};") ||
                !source.contains(name + " = ") || !source.contains("if (" + name + ")")) {
                throw std::runtime_error{"MSL lost a condition declaration, assignment, or snapshot read"};
            }
        }

        std::vector<ir::NodeId> locals;
        std::vector<ir::NodeId> zero_initialized;
        unsigned for_count = 0u, atomic_count = 0u;
        const auto visit = [&](auto &&self, ir::BlockId id) -> void {
            for (const auto &statement : function.block(id).statements) {
                if (statement.kind == ir::StatementKind::declare_local) {
                    locals.push_back(statement.operands[0]);
                    if (statement.operands[1] == ir::invalid_node) {
                        zero_initialized.push_back(statement.operands[0]);
                    }
                } else if (statement.kind == ir::StatementKind::for_) {
                    ++for_count;
                    locals.push_back(statement.operands[0]);
                } else if (statement.kind == ir::StatementKind::expression &&
                           function.node(statement.operands[0]).kind == ir::NodeKind::atomic_fetch_add) {
                    ++atomic_count;
                    locals.push_back(statement.operands[0]);
                }
                if (statement.body != ir::invalid_block) { self(self, statement.body); }
                if (statement.else_body != ir::invalid_block) { self(self, statement.else_body); }
            }
        };
        visit(visit, function.entry_block);
        if (!for_count || !atomic_count || zero_initialized.empty()) {
            throw std::runtime_error{"declaration regression did not record all declaration paths"};
        }
        auto first_assignment = source.size();
        for (auto local : locals) {
            const auto name = "v" + std::to_string(local);
            const auto assignment = source.find(name + " = ");
            if (assignment == std::string_view::npos) {
                throw std::runtime_error{"MSL lost a local's original initialization or atomic operation"};
            }
            first_assignment = std::min(first_assignment, assignment);
        }
        for (auto local : locals) {
            const auto declaration = " v" + std::to_string(local) + "{};";
            const auto position = source.find(declaration);
            if (position == std::string_view::npos || position >= first_assignment ||
                source.find(declaration, position + declaration.size()) != std::string_view::npos) {
                throw std::runtime_error{"MSL local was not declared exactly once before function statements"};
            }
        }
        for (auto local : zero_initialized) {
            const auto assignment = source.find("v" + std::to_string(local) + " = ");
            const auto line = source.substr(assignment, source.find('\n', assignment) - assignment);
            if (!line.contains("{};")) {
                throw std::runtime_error{"MSL default initialization did not reset at its original statement"};
            }
        }
        if (source.contains("for (uint v") || source.contains("auto v")) {
            throw std::runtime_error{"MSL still declares induction or atomic values inside control flow"};
        }
    };
    Kernel1D compute = [record](BufferReadWrite<std::uint32_t> output) { output.write(0u, record(output)); };
    check_source(runes::tests::executable(compute),
                 require(codegen::compile_msl(runes::tests::executable(compute))).source);

    using Positions = StageIO<Position>;
    using Colors = StageIO<Color<0, float4>>;
    using LocalResources = ResourceContract<Resource<"data", BufferReadWrite<std::uint32_t>>>;
    auto vertex = make_vertex_shader<EmptyIO, Positions, LocalResources>(
        [record](VertexInput<EmptyIO>, VertexOutput<Positions> output, auto resources) {
            const auto value = cast<float>(record(resources.template get<"data">()));
            output.position(dsl::make_float4(value, 0.0f, 0.0f, 1.0f));
        });
    auto fragment = make_fragment_shader<EmptyIO, Colors, LocalResources>(
        [record](FragmentInput<EmptyIO>, FragmentOutput<Colors> output, auto resources) {
            const auto value = cast<float>(record(resources.template get<"data">()));
            output.color(dsl::make_float4(value, 0.0f, 0.0f, 1.0f));
        });
    const auto msl = require(codegen::compile_graphics_msl(
        runes::tests::executable(vertex), runes::tests::executable(fragment), VertexLayout{sizeof(float4)}));
    const auto fragment_start = msl.source.find("fragment float4 runes_fragment_main(");
    if (fragment_start == std::string::npos) { throw std::runtime_error{"missing MSL fragment stage"}; }
    const std::string_view source{msl.source};
    check_source(runes::tests::executable(vertex), source.substr(0u, fragment_start));
    check_source(runes::tests::executable(fragment), source.substr(fragment_start));
}

void texture_access_codegen() {
    using Positions = StageIO<Position>;
    using Colors = StageIO<Color<0, float4>>;
    using Textures = ResourceContract<Resource<"sampled", TextureRead<float4>>,
                                      Resource<"read", TextureRead<float4>>,
                                      Resource<"unused", TextureRead<float4>>,
                                      Resource<"sampler", SamplerRef>>;
    const auto read = [](auto resources) {
        return resources.template get<"sampled">().sample_level(
                   resources.template get<"sampler">(), float2{.5f, .5f}, 0.f) +
               resources.template get<"read">().read(uint2{0, 0});
    };
    const auto vertex = make_vertex_shader<EmptyIO, Positions, Textures>(
        [read](VertexInput<EmptyIO>, VertexOutput<Positions> out, auto resources) { out.position(read(resources)); });
    const auto fragment = make_fragment_shader<EmptyIO, Colors, Textures>(
        [read](FragmentInput<EmptyIO>, FragmentOutput<Colors> out, auto resources) { out.color(read(resources)); });
    const auto compile = [](const ir::Function &v, const ir::Function &f) {
        return codegen::compile_graphics_msl(v, f, VertexLayout{sizeof(float4)});
    };
    const auto artifact = require(compile(runes::tests::executable(vertex), runes::tests::executable(fragment)));
    const std::string_view source{artifact.source};
    const auto fragment_start = source.find("fragment float4 runes_fragment_main(");
    if (fragment_start == std::string_view::npos) throw std::runtime_error{"missing MSL fragment stage"};
    for (const auto stage : {source.substr(0, fragment_start), source.substr(fragment_start)}) {
        if (!stage.contains("texture2d<float, access::sample> arg0") ||
            !stage.contains("texture2d<float, access::read> arg1") ||
            !stage.contains("texture2d<float, access::read> arg2"))
            throw std::runtime_error{"raster MSL did not preserve each texture's access mode"};
    }
    for (const bool vertex_stage : {false, true}) {
        for (const bool writable : {false, true}) {
            auto v = runes::tests::executable(vertex), f = runes::tests::executable(fragment);
            auto &stage = vertex_stage ? v : f;
            if (writable) {
                stage.parameters[0].access = runes::ResourceAccess::read_write;
            } else {
                auto unused_read = *std::find_if(stage.nodes.begin(), stage.nodes.end(), [](const auto &node) {
                    return node.kind == ir::NodeKind::texture_read;
                });
                unused_read.id = static_cast<ir::NodeId>(stage.nodes.size());
                unused_read.index = 0;
                stage.nodes.push_back(std::move(unused_read));
            }
            const auto result = compile(v, f);
            if (result || result.error().code != ErrorCode::unsupported ||
                result.error().message != "a v0.1 raster texture cannot mix sampling with read/write access")
                throw std::runtime_error{"raster MSL accepted mixed texture access in a shader stage"};
        }
    }
}
#endif

} // namespace

int main(int argc, char **argv) {
    try {
#ifdef RUNES_TEST_MSL_GRAPHICS
        branch_condition_codegen();
        texture_access_codegen();
#endif
        inspection_and_diagnostics();
        unreachable_block();
        auto compute = interpreter::create_device();
        tests::check_immutable_raster_bindings(compute, std::make_shared<RecordingDevice>(compute));
        auto recorder = std::make_shared<RecordingDevice>(compute);
        graphics::Device device{recorder};
        structured_stages(device, *recorder);
        using Inputs = StageIO<Attribute<"position", float4, 0>>;
        using Outputs = StageIO<Position>;
        using Colors = StageIO<Color<0, float4>>;
        auto vertex = make_vertex_shader<Inputs, Outputs>(
            [](VertexInput<Inputs> input, VertexOutput<Outputs> output) {
                output.position(input.get<0>());
            });
        auto fragment = make_fragment_shader<EmptyIO, Colors>(
            [](FragmentInput<EmptyIO>, FragmentOutput<Colors> output) {
                output.color(float4{1, 0, 0, 1});
            });
        VertexLayout layout{sizeof(float4)};
        layout.attribute<float4>(0, 0);
        if (vertex.entry().preparation_diagnostics().expanded.nodes || fragment.entry().preparation_diagnostics().expanded.nodes)
            throw std::runtime_error{"shader construction eagerly expanded executable IR"};
        CompilationDiagnostics compilation;
        auto pipeline = require(device.compile<float4>(vertex, fragment, layout, {}, {.diagnostics = &compilation}));
        if (!compilation.vertex_preparation || !compilation.fragment_preparation ||
            !compilation.vertex_preparation->expanded.nodes || !compilation.fragment_preparation->expanded.nodes)
            throw std::runtime_error{"raster preparation diagnostics are missing"};
        const auto stale_diagnostics = [&] {
            compilation.backend_cache_hit = compilation.backend_cache_lookup = true;
            compilation.backend_lowering_ms = 42.;
            compilation.vertex_preparation.emplace();
        };
        const auto check_cleared = [&] {
            if (compilation.backend_cache_hit || compilation.backend_cache_lookup ||
                compilation.backend_lowering_ms || compilation.vertex_preparation)
                throw std::runtime_error{"failed compilation retained an earlier invocation's diagnostics"};
        };
        stale_diagnostics();
        if (device.compile<float4>(vertex, fragment, VertexLayout{1}, {}, {.diagnostics = &compilation}))
            throw std::runtime_error{"invalid stride accepted"};
        check_cleared();
        stale_diagnostics();
        auto failed = make_fragment_shader<EmptyIO, Colors>([](auto, auto) { throw std::runtime_error{"fail"}; });
        if (device.compile<float4>(vertex, failed, layout, {}, {.diagnostics = &compilation}))
            throw std::runtime_error{"failed shader accepted"};
        check_cleared();
        stale_diagnostics();
        if (compute.implementation()->compile(std::shared_ptr<const ir::Function>{}, {.diagnostics = &compilation}))
            throw std::runtime_error{"null entry accepted"};
        check_cleared();
        stale_diagnostics();
        Kernel1D broken = [] { throw std::runtime_error{"fail"}; };
        if (compute.compile(broken, {.diagnostics = &compilation})) throw std::runtime_error{"failed kernel accepted"};
        check_cleared();
        auto original_identity = recorder->last_fragment->preparation_identity;
        (void)require(device.compile<float4>(vertex, fragment, layout, {}, {.max_specializations_per_region = 0}));
        if (recorder->last_fragment->preparation_identity == original_identity)
            throw std::runtime_error{"raster preparation ignores common compile options"};
        auto constants = require(compute.create_immutable_buffer<float>(std::array{0.75f}));
        auto captured = make_fragment_shader<EmptyIO, Colors>([&](auto, auto output) {
            output.color(make_float4(constants->read(0u), 0.f, 0.f, 1.f));
        });
        (void)require(device.compile<float4>(vertex, captured, layout));
        if (recorder->last_fragment->diagnostics.optimizations.table_components_folded == 0)
            throw std::runtime_error{"raster immutable facts did not reach shared preparation"};
        const std::array<float4, 3> vertices{{{-1, -1, 0, 1}, {1, -1, 0, 1}, {0, 1, 0, 1}}};
        auto vertex_buffer = device.create_vertex_buffer<float4>(vertices);
        auto target = device.create_render_target(8, 8);
        {
            auto owned_target = device.create_render_target(8, 8);
            auto owned_depth = device.create_depth_target(8, 8);
            auto original = owned_target.texture().binding().texture;
            RenderEncoder clear;
            require(clear.begin_pass(owned_target, {}, &owned_depth));
            owned_target = {};
            owned_depth = {};
            auto moved = std::move(clear);
            require_error(clear.set_scissor({.width = 8, .height = 8}), ErrorCode::invalid_control_flow,
                          "moved encoder retained an active pass");
            require(moved.set_scissor({.width = 8, .height = 8}));
            require(moved.end_pass());
            CommandEncoder commands;
            require(device.append(commands, std::move(moved)));
            if (commands.empty() || recorder->passes.size() != 1 || !recorder->passes.back().draws.empty() ||
                recorder->passes.back().color != original || !recorder->passes.back().depth)
                throw std::runtime_error{"clear-only pass lost owned attachments"};
            RenderEncoder noop;
            require(noop.begin_pass(target, {.clear = false}));
            require(noop.end_pass());
            CommandEncoder empty;
            require(device.append(empty, std::move(noop)));
            if (!empty.empty() || recorder->passes.size() != 1)
                throw std::runtime_error{"load-only empty pass emitted a command"};
            RenderEncoder active;
            require(active.begin_pass(target));
            require_error(device.append(empty, std::move(active)), ErrorCode::invalid_control_flow,
                          "unfinished render pass was accepted");
            const std::array<std::uint16_t, 3> indices{0, 1, 2};
            auto index_buffer = device.create_index_buffer<std::uint16_t>(indices);
            RenderEncoder multiple;
            require(multiple.begin_pass(target));
            require(multiple.draw_indexed(pipeline.bind(vertex_buffer, index_buffer), 3));
            require(multiple.set_scissor({.x = 1, .y = 2, .width = 4, .height = 3}));
            require(multiple.draw_indexed(pipeline.bind(vertex_buffer, index_buffer), 3));
            require(multiple.end_pass());
            require(multiple.begin_pass(target, {.clear = false}));
            require(multiple.draw_indexed(pipeline.bind(vertex_buffer, index_buffer), 3));
            require(multiple.end_pass());
            if (multiple.dependency_count() != 1)
                throw std::runtime_error{"pass resource usage created missing or self dependencies"};
            require(device.append(commands, std::move(multiple)));
            if (recorder->passes.size() != 3 || recorder->passes[1].draws.size() != 2 ||
                recorder->passes[1].draws[0].scissor.x != 0 || recorder->passes[1].draws[1].scissor.x != 1)
                throw std::runtime_error{"draws did not preserve order inside one pass"};
            using WriteResources = ResourceContract<Resource<"buffer", BufferWrite<float>>>;
            auto writable = make_fragment_shader<EmptyIO, Colors, WriteResources>([](auto, auto output, auto resources) {
                resources.template get<"buffer">().write(0u, 1.f);
                output.color(float4{1, 0, 0, 1});
            });
            auto write_pipeline = require(device.compile<float4>(vertex, writable, layout));
            auto writes = compute.create_buffer<float>(1);
            auto bind_write = [&] { return write_pipeline.bind(vertex_buffer, index_buffer, ResourceSet<EmptyResources>{},
                bind_resources<WriteResources>(bind<"buffer">(writes))); };
            RenderEncoder conflict;
            require(conflict.begin_pass(target));
            require(conflict.draw_indexed(bind_write(), 3));
            require_error(conflict.draw_indexed(bind_write(), 3), ErrorCode::invalid_control_flow,
                          "in-pass shader dependency was accepted");
            require(conflict.end_pass());
            require(conflict.begin_pass(target, {.clear = false}));
            require(conflict.draw_indexed(bind_write(), 3));
            require(conflict.end_pass());
        }

        if (argc == 2 && std::string_view{argv[1]} == "--benchmark") {
            constexpr std::uint32_t index_count = 1'000'000;
            constexpr std::uint32_t draw_count = 200;
            const std::vector<std::uint32_t> indices(index_count, 2u);
            auto index_buffer = device.create_index_buffer<std::uint32_t>(indices);
            RenderEncoder encoder;
            require(encoder.begin_pass(target));
            const auto start = std::chrono::steady_clock::now();
            for (std::uint32_t i = 0; i < draw_count; ++i) {
                require(encoder.draw_indexed(pipeline.bind(vertex_buffer, index_buffer), index_count));
            }
            const auto elapsed = std::chrono::steady_clock::now() - start;
            require(encoder.end_pass());
            std::cout << draw_count << " draws of " << index_count << " indices recorded in "
                      << std::chrono::duration<double, std::milli>{elapsed}.count() << " ms\n";
            return 0;
        }

        auto validate_index_ranges = [&]<GraphicsIndex Index>() {
            const std::array<Index, 3> valid_indices{0u, 1u, 2u};
            auto valid_buffer = device.create_index_buffer<Index>(valid_indices);
            const std::array<Index, 5> mixed_indices{
                std::numeric_limits<Index>::max(), 0u, 1u, 2u, 3u};
            auto mixed_buffer = device.create_index_buffer<Index>(mixed_indices);
            RenderEncoder ranges;
            require(ranges.begin_pass(target));
            require(ranges.draw_indexed(pipeline.bind(vertex_buffer, valid_buffer), 3u));
            require(ranges.draw_indexed(pipeline.bind(vertex_buffer, valid_buffer), 2u, 1u));
            require(ranges.draw_indexed(pipeline.bind(vertex_buffer, mixed_buffer), 3u, 1u));
            require_error(ranges.draw_indexed(pipeline.bind(vertex_buffer, mixed_buffer), 1u),
                          ErrorCode::out_of_bounds, "maximum index value was accepted");
            require_error(ranges.draw_indexed(pipeline.bind(vertex_buffer, mixed_buffer), 3u, 2u),
                          ErrorCode::out_of_bounds, "index equal to vertex count was accepted");
            require(ranges.end_pass());
        };
        validate_index_ranges.template operator()<std::uint16_t>();
        validate_index_ranges.template operator()<std::uint32_t>();

        RenderEncoder encoder;
        require(encoder.begin_pass(target));
        const std::array viewport_fields{&Viewport::x, &Viewport::y, &Viewport::width,
                                         &Viewport::height, &Viewport::near_depth,
                                         &Viewport::far_depth};
        for (const auto field : viewport_fields) {
            for (const auto invalid : {std::numeric_limits<double>::quiet_NaN(),
                                        std::numeric_limits<double>::infinity(),
                                        -std::numeric_limits<double>::infinity()}) {
                Viewport viewport{.width = 8.0, .height = 8.0};
                viewport.*field = invalid;
                require_error(encoder.set_viewport(viewport), ErrorCode::invalid_binding,
                              "non-finite viewport field was accepted");
            }
        }
        require(encoder.set_viewport({.x = -1, .y = -1, .width = 8, .height = 8,
                                       .near_depth = 0.5, .far_depth = 0.5}));
        require(encoder.end_pass());
        std::cout << "Portable index validation and viewport contracts passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
