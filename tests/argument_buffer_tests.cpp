#include "backend_device.hpp"
#include <runes/codegen/msl.hpp>

#include <array>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace runes;

namespace {
using U32 = std::uint32_t;
void check(bool condition, const char *message) {
    if (!condition) { throw std::runtime_error{message}; }
}
template<typename T> T require(std::expected<T, Error> value) {
    if (!value) { throw std::runtime_error{value.error().describe()}; }
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) { throw std::runtime_error{value.error().describe()}; }
}

ir::Function resources(ir::ParameterKind kind, U32 count) {
    Kernel1D empty = [] {};
    auto function = empty.ir_function();
    for (U32 i = 0; i < count; ++i) {
        function.parameters.push_back({.name = "arg" + std::to_string(i), .kind = kind,
            .element_type = kind == ir::ParameterKind::sampler ? ir::Type{}
                          : kind == ir::ParameterKind::texture ? ir::type_of<float4>()
                          : ir::type_of<U32>()});
    }
    return function;
}

void codegen_boundaries() {
    const std::array cases{
        std::pair{ir::ParameterKind::buffer, 29u},
        std::pair{ir::ParameterKind::uniform, 29u},
        std::pair{ir::ParameterKind::texture, 31u},
        std::pair{ir::ParameterKind::sampler, 16u}};
    for (const auto &[kind, limit] : cases) {
        const auto direct = require(codegen::compile_msl(resources(kind, limit)));
        check(!direct.bindings.uses_argument_buffer && direct.source.find("[[id(") == std::string::npos,
              "small compute kernels changed their direct binding ABI");
        for (const auto count : {limit + 1u, 64u}) {
            const auto packed = require(codegen::compile_msl(resources(kind, count)));
            check(packed.bindings.uses_argument_buffer &&
                  packed.source.find("arg" + std::to_string(count - 1u) + " [[id(" +
                                     std::to_string(count - 1u) + ")]]") != std::string::npos,
                  "overflow resources did not receive argument-buffer IDs");
            check(packed.bindings.metadata_buffer_slot == 1u,
                  "overflow metadata does not use its reserved direct buffer slot");
            for (U32 i = 0; i < count; ++i) {
                check(packed.bindings.parameters[i].slot == i,
                      "argument-buffer layout did not preserve parameter order");
            }
        }
    }
    auto graphics = resources(ir::ParameterKind::buffer, 31u);
    graphics.entry = ir::EntryKind::fragment;
    graphics.dimensions = 0;
    check(!codegen::msl_binding_layout(graphics), "graphics overflow unexpectedly changed its ABI");
}

void dispatch_raw(Device &device, std::shared_ptr<detail::PipelineImpl> pipeline,
                  std::vector<detail::ResourceBinding> bindings) {
    detail::CommandList commands;
    commands.commands.emplace_back(detail::DispatchCommand{.pipeline = std::move(pipeline),
        .bindings = std::move(bindings), .dispatch = DispatchSize::one(1u),
        .threadgroup = ThreadgroupSize::one(1u)});
    commands.usages.push_back(detail::command_usages(commands.commands.back()));
    auto stream = require(device.implementation()->default_stream());
    require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
}

bool unused_arguments(Device &device) {
    // Compile and dispatch an entirely unused argument table. Function reflection
    // must retain enough layout information to encode all declared members.
    auto compiled = device.implementation()->compile(
        std::make_shared<const ir::Function>(resources(ir::ParameterKind::buffer, 34u)), {});
    if (!compiled && device.implementation()->kind() == detail::BackendKind::metal &&
        compiled.error().code == ErrorCode::unsupported && compiled.error().message ==
            "compute resources exceed direct Metal bindings and require Tier 2 argument buffers") {
        std::cerr << compiled.error().describe() << '\n';
        return false;
    }
    const std::array initial{23u, 0u};
    auto input = require(device.create_buffer<U32>(std::span{initial}));
    dispatch_raw(device, require(std::move(compiled)),
                 std::vector<detail::ResourceBinding>(34u, input.binding()));

    // Keep live first/last members with unused resources of every non-ray kind
    // between them, so compiler elimination cannot silently shift the IDs.
    Kernel1D sparse = [](BufferWrite<U32> output, BufferRead<U32> input) {
        output.write(0u, input.read(0u) + input.size());
    };
    auto function = sparse.ir_function();
    const auto last = function.parameters.back();
    function.parameters.pop_back();
    auto output = device.create_buffer<U32>(1u);
    auto uniform = device.create_uniform(7u);
    auto texture = device.create_texture2d<float4>(1u, 1u);
    auto sampler = device.create_sampler({});
    std::vector<detail::ResourceBinding> bindings{output.binding()};
    for (U32 i = 1u; i <= 32u; ++i) {
        const auto kind = i == 30u ? ir::ParameterKind::uniform
                        : i == 31u ? ir::ParameterKind::texture
                        : i == 32u ? ir::ParameterKind::sampler : ir::ParameterKind::buffer;
        function.parameters.push_back({.name = "arg" + std::to_string(i), .kind = kind,
            .element_type = kind == ir::ParameterKind::sampler ? ir::Type{}
                          : kind == ir::ParameterKind::texture ? ir::type_of<float4>()
                          : ir::type_of<U32>()});
        bindings.push_back(i == 30u ? uniform.binding() : i == 31u ? texture.binding()
                         : i == 32u ? sampler.binding() : input.binding());
    }
    function.parameters.push_back(last);
    function.parameters.back().name = "arg33";
    bindings.push_back(input.binding());
    for (auto &node : function.nodes) {
        if ((node.kind == ir::NodeKind::buffer_read || node.kind == ir::NodeKind::buffer_size) &&
            node.index == 1u) { node.index = 33u; }
    }
    auto pipeline = require(device.implementation()->compile(
        std::make_shared<const ir::Function>(std::move(function)), {}));
    dispatch_raw(device, std::move(pipeline), std::move(bindings));
    check(require(output.download())[0] == 25u,
          "unused argument-buffer members changed the layout or live resource IDs");
    return true;
}

void buffers_and_uniforms(Device &device) {
    std::vector<Buffer<U32>> buffers;
    U32 expected_sum = 0;
    for (U32 i = 0; i < 32u; ++i) {
        std::vector<U32> initial(i % 4u + 2u, i + 1u);
        buffers.push_back(require(device.create_buffer<U32>(std::span{initial})));
        expected_sum += i + 1u + static_cast<U32>(initial.size());
    }
    Kernel1D kernel = [buffers](BufferRead<U32> input, BufferWrite<U32> output,
                                Uniform<bool> flag, Uniform<float3> vector,
                                Uniform<float3x3> matrix, BufferWrite<float> values) {
        Var<std::uint32_t> sum = input.read(0);
        for (const auto &buffer : buffers) {
            const auto previous = buffer->atomic_fetch_add(0, 1u);
            sum.store(sum.load() + (previous + buffer->size()));
            buffer->write(1, previous + 10u);
        }
        output.write(0, sum.load());
        output.write(1, input.size());
        values.write(0, cast<float>(flag.value()));
        const auto v = vector.value();
        const auto m = matrix.value();
        [&]<std::size_t... Row>(std::index_sequence<Row...>) {
            (values.write(static_cast<U32>(1u + Row), dsl::extract<Row>(v)), ...);
            const auto column = [&]<std::size_t Column>() {
                const auto c = dsl::extract<Column>(m);
                (values.write(static_cast<U32>(4u + Column * 3u + Row), dsl::extract<Row>(c)), ...);
            };
            (column.template operator()<Row>(), ...);
        }(std::make_index_sequence<3>{});
    };
    check(!kernel.build_error() && kernel.ir_function().parameters.size() == 38u,
          "high-resource buffer/uniform kernel did not capture every resource");
    require(codegen::compile_msl(kernel.ir_function()));
    auto pipeline = require(device.compile(kernel));
    const std::array initial_a{7u};
    const std::array initial_b{19u, 0u, 0u};
    auto input_a = require(device.create_buffer<U32>(std::span{initial_a}));
    auto input_b = require(device.create_buffer<U32>(std::span{initial_b}));
    auto output_a = device.create_buffer<U32>(2), output_b = device.create_buffer<U32>(2);
    auto values_a = device.create_buffer<float>(13), values_b = device.create_buffer<float>(13);
    auto flag = device.create_uniform(true);
    auto vector = device.create_uniform(float3{2.f, 3.f, 5.f});
    const float3x3 first{{float3{7, 11, 13}, float3{17, 19, 23}, float3{29, 31, 37}}};
    const float3x3 second{{float3{41, 43, 47}, float3{53, 59, 61}, float3{67, 71, 73}}};
    auto matrix = device.create_uniform(first);
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input_a, output_a, flag, vector, matrix, values_a), 1u, 1u));
    require(commands.update(flag, false));
    require(commands.update(vector, float3{79.f, 83.f, 89.f}));
    require(commands.update(matrix, second));
    require(commands.dispatch(pipeline(input_b, output_b, flag, vector, matrix, values_b), 1u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output_a.download()) == std::vector<U32>{expected_sum + 7u, 1u} &&
          require(output_b.download()) == std::vector<U32>{expected_sum + 32u + 19u, 3u},
          "argument-buffer dispatches lost resource identity, atomic ordering, or buffer lengths");
    check(require(values_a.download()) == std::vector<float>{1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37} &&
          require(values_b.download()) == std::vector<float>{0, 79, 83, 89, 41, 43, 47, 53, 59, 61, 67, 71, 73},
          "argument-buffer uniforms lost bool/vector/matrix alignment or ordered updates");
    CommandEncoder reuse;
    require(reuse.dispatch(pipeline(input_a, output_a, flag, vector, matrix, values_a), 1u, 1u));
    require(require(device.submit(std::move(reuse))).wait());
    check(require(output_a.download())[0] == expected_sum + 64u + 7u,
          "argument-buffer pipeline reuse retained stale resource state");
    for (U32 i = 0; i < buffers.size(); ++i) {
        const auto actual = require(buffers[i].download());
        check(actual[0] == i + 4u && actual[1] == i + 13u,
              "argument-buffer read/write/atomic access did not reach the bound buffer");
    }
    CommandEncoder aliased;
    require(aliased.dispatch(pipeline(buffers[0], output_a, flag, vector, matrix, values_a), 1u, 1u));
    require(require(device.submit(std::move(aliased))).wait());
    check(require(output_a.download()) == std::vector<U32>{expected_sum + 100u, 2u},
          "explicit read alias and captured read/write binding lost their shared buffer state");
}

void textures_and_samplers(Device &device) {
    std::vector<Texture2D<float4>> textures;
    for (U32 i = 0; i < 32u; ++i) {
        auto texture = device.create_texture2d<float4>(1, 1);
        const std::array pixel{float4{static_cast<float>(i + 1u), 2.f, 3.f, 4.f}};
        require(texture.upload(std::span{pixel}));
        textures.push_back(texture);
    }
    Kernel1D read_write = [textures](TextureWrite<float4> output) {
        Var<runes::float4> sum = float4{};
        for (const auto &texture : textures) { sum.store(sum.load() + (texture->read(uint2{0, 0}))); }
        output.write(uint2{0, 0}, sum.load());
    };
    check(!read_write.build_error() && read_write.ir_function().parameters.size() == 33u,
          "texture overflow test did not bind 33 distinct textures");
    require(codegen::compile_msl(read_write.ir_function()));
    auto target = device.create_texture2d<float4>(1, 1);
    auto pipeline = require(device.compile(read_write));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(target), 1u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(target.download())[0] == float4{528, 64, 96, 128},
          "argument-buffer texture read/write access lost a texture binding");

    std::vector<Sampler> samplers;
    for (U32 i = 0; i < 17u; ++i) { samplers.push_back(device.create_sampler({})); }
    Kernel1D sample = [samplers](TextureRead<float4> input, BufferWrite<float4> output) {
        Var<runes::float4> sum = float4{};
        for (const auto &sampler : samplers) {
            sum.store(sum.load() + (input.sample_level(sampler, float2{.5f, .5f}, 0.f)));
        }
        output.write(0, sum.load());
    };
    check(!sample.build_error() && sample.ir_function().parameters.size() == 19u,
          "sampler overflow test did not bind 17 distinct samplers");
    require(codegen::compile_msl(sample.ir_function()));
    auto sampled = device.create_buffer<float4>(1);
    auto sample_pipeline = require(device.compile(sample));
    CommandEncoder sample_commands;
    require(sample_commands.dispatch(sample_pipeline(textures[0], sampled), 1u, 1u));
    require(require(device.submit(std::move(sample_commands))).wait());
    check(require(sampled.download())[0] == float4{17, 34, 51, 68},
          "argument-buffer sampler access lost a sampler binding");
}
} // namespace

int main(int argc, char **argv) {
    try {
        codegen_boundaries();
        auto selected = tests::create_device(argc > 1 ? argv[1] : "");
        if (!selected) {
            std::cerr << selected.error().describe() << '\n';
            return selected.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        if (!unused_arguments(*selected)) { return 77; }
        buffers_and_uniforms(*selected);
        textures_and_samplers(*selected);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
