#include <runes/graphics.hpp>
#include <runes/interpreter.hpp>
#include <runes/codegen/msl.hpp>

#include <array>
#include <chrono>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace runes;
using namespace runes::graphics;

namespace {

// Exercise portable recording with real host resource storage, without a GPU.
class RecordingDevice final : public graphics::detail::GraphicsDeviceImpl {
    std::shared_ptr<runes::detail::DeviceImpl> _device;

public:
    explicit RecordingDevice(const runes::Device &device) : _device{device.implementation()} {}
    std::string name() const override { return "recording validation device"; }
    std::shared_ptr<runes::detail::DeviceImpl> device() const override { return _device; }
    std::expected<std::shared_ptr<graphics::detail::RenderPipelineImpl>, Error>
    compile(std::shared_ptr<const ir::Function> vertex,
            std::shared_ptr<const ir::Function> fragment,
            VertexLayout layout, PipelineDesc descriptor) override {
        auto pipeline = std::make_shared<graphics::detail::RenderPipelineImpl>();
        pipeline->owner = _device;
        pipeline->device_id = _device->device_id();
        pipeline->vertex = std::move(vertex);
        pipeline->fragment = std::move(fragment);
        pipeline->layout = std::move(layout);
        pipeline->descriptor = descriptor;
        return pipeline;
    }
    std::expected<std::shared_ptr<runes::detail::ExtensionCommand>, Error>
    encode(graphics::detail::DrawCommand) override {
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "recording validation does not execute draws"});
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

void branch_condition_codegen() {
    const auto record = [] {
        UInt value = 1u, result = 0u;
        if_else(value == 1u, [&] { result = 1u; }, [&] { result = 2u; });
        auto assigned = def(true);
        if_(assigned, [&] { assigned = false; });
        return result;
    };
    const auto check_source = [](const ir::Function &function, std::string_view source) {
        std::vector<ir::NodeId> conditions;
        for (const auto &statement : function.block(function.entry_block).statements) {
            if (statement.kind == ir::StatementKind::if_) {
                conditions.push_back(statement.operands[0]);
            }
        }
        if (conditions.size() != 2u) { throw std::runtime_error{"missing recorded branch conditions"}; }
        // Check the generated workaround itself even on hosts without Metal.
        // The second declaration must survive: its branch assigns to it.
        const auto fused = "v" + std::to_string(conditions[0]);
        const auto retained = "v" + std::to_string(conditions[1]);
        if (source.contains("bool " + fused + " =") || source.contains("if (" + fused + ")") ||
            !source.contains("bool " + retained + " =") || !source.contains("if (" + retained + ")")) {
            throw std::runtime_error{"MSL did not fuse the single-use condition or lost an assigned local"};
        }
    };
    Kernel1D compute = [record](BufferWrite<std::uint32_t> output) { output.write(0u, record()); };
    check_source(compute.ir_function(), require(codegen::compile_msl(compute.ir_function())).source);

    // Validation and emission ignore unreachable statements. Counting their
    // references must not index past the node array (empty in this example).
    Kernel1D empty = [] {};
    auto unreachable = empty.ir_function();
    unreachable.blocks.push_back(ir::Block{
        .id = static_cast<ir::BlockId>(unreachable.blocks.size()),
        .statements = {ir::Statement{.kind = ir::StatementKind::expression,
            .operands = {0u, ir::invalid_node, ir::invalid_node, ir::invalid_node}}}});
    require(ir::validate(unreachable));
    (void)require(codegen::compile_msl(unreachable));

    using Positions = StageIO<Position>;
    using Colors = StageIO<Color<0, float4>>;
    auto vertex = make_vertex_shader<EmptyIO, Positions>(
        [record](VertexInput<EmptyIO>, VertexOutput<Positions> output) {
            const auto value = cast<float>(record());
            output.position(dsl::make_float4(value, 0.0f, 0.0f, 1.0f));
        });
    auto fragment = make_fragment_shader<EmptyIO, Colors>(
        [record](FragmentInput<EmptyIO>, FragmentOutput<Colors> output) {
            const auto value = cast<float>(record());
            output.color(dsl::make_float4(value, 0.0f, 0.0f, 1.0f));
        });
    const auto msl = require(graphics::detail::compile_graphics_msl(
        vertex.ir_function(), fragment.ir_function(), VertexLayout{sizeof(float4)}));
    const auto fragment_start = msl.source.find("fragment float4 runes_fragment_main(");
    if (fragment_start == std::string::npos) { throw std::runtime_error{"missing MSL fragment stage"}; }
    const std::string_view source{msl.source};
    check_source(vertex.ir_function(), source.substr(0u, fragment_start));
    check_source(fragment.ir_function(), source.substr(fragment_start));
}

} // namespace

int main(int argc, char **argv) {
    try {
        branch_condition_codegen();
        auto compute = interpreter::create_device();
        graphics::Device device{std::make_shared<RecordingDevice>(compute)};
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
        auto pipeline = require(device.compile<float4>(vertex, fragment, layout));
        const std::array<float4, 3> vertices{{{-1, -1, 0, 1}, {1, -1, 0, 1}, {0, 1, 0, 1}}};
        auto vertex_buffer = device.create_vertex_buffer<float4>(vertices);
        auto target = device.create_render_target(8, 8);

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
