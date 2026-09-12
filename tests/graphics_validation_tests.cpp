#include <runes/graphics.hpp>
#include <runes/interpreter.hpp>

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

} // namespace

int main(int argc, char **argv) {
    try {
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
