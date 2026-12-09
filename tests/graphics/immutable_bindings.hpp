#pragma once
#include <runes/graphics.hpp>
#include <array>
#include <stdexcept>

namespace runes::tests {
inline void check_immutable_raster_bindings(const Device &device,
    const std::shared_ptr<graphics::GraphicsDeviceImpl> &backend) {
    using namespace graphics;
    const auto require = []<typename T>(std::expected<T, Error> result) {
        if (!result) throw std::runtime_error{result.error().describe()};
        return std::move(*result);
    };
    using Values = ResourceContract<Resource<"value", BufferRead<float4>>>;
    using Inputs = StageIO<Attribute<"position", float4, 0>>;
    auto vertex = make_vertex_shader<Inputs, StageIO<Position>, Values>([](auto in, auto out, auto resources) {
        out.position(in.template get<0>() + resources.template get<"value">().read(0u));
    });
    auto fragment = make_fragment_shader<EmptyIO, StageIO<Color<>>, Values>([](auto, auto out, auto resources) {
        out.color(resources.template get<"value">().read(0u));
    });
    auto original = require(device.create_immutable_buffer<float4>(std::array{float4{31, 0, 0, 1}}));
    const auto words = original.state()->immutable_words();
    std::vector facts{ir::ImmutableBufferFacts{0, type_of<float4>(), 1, {words.begin(), words.end()}}};
    auto vs = std::make_shared<compiler::PreparedEntry>(require(compiler::prepare_entry({vertex.ast_ptr(), nullptr, {.immutable_buffers = facts}})));
    auto fs = std::make_shared<compiler::PreparedEntry>(require(compiler::prepare_entry({fragment.ast_ptr(), nullptr, {.immutable_buffers = facts}})));
    // The prepared artifact owns its proof after the caller's facts go away.
    facts.clear();
    VertexLayout layout{sizeof(float4)};
    layout.attribute<float4>(0, 0);
    auto pipeline = require(backend->compile({vs, fs, layout}));
    auto equivalent = require(device.create_immutable_buffer<float4>(std::array{float4{31, 0, 0, 1}}));
    auto different = require(device.create_immutable_buffer<float4>(std::array{float4{7, 0, 0, 1}}));
    auto opaque = require(device.create_immutable_buffer<float4>(std::array{float4{31, 0, 0, 1}}, ImmutableBufferPolicy::opaque));
    auto mutable_buffer = device.create_buffer<float4>(1);
    auto vertices = std::make_shared<VertexBufferState>();
    vertices->stride = sizeof(float4); vertices->count = 3;
    vertices->storage = device.implementation()->create_buffer({{}, sizeof(float4), 3});
    auto indices = std::make_shared<IndexBufferState>();
    indices->type = IndexType::u32; indices->count = 3;
    indices->storage = device.implementation()->create_buffer({{}, sizeof(std::uint32_t), 3});
    auto target = device.create_texture2d<float4>(2, 2);
    DrawCommand draw{.pipeline = pipeline, .vertices = vertices, .indices = indices,
        .vertex_resources = {equivalent.binding()}, .fragment_resources = {equivalent.binding()},
        .viewport = {.width = 2, .height = 2}, .scissor = {.width = 2, .height = 2}, .index_count = 3};
    RenderPassCommand pass{target.binding().texture, nullptr, {}, {draw}};
    if (!validate_render_pass(pass, device.id())) throw std::runtime_error{"equivalent immutable bindings rejected"};
    original = {};
    for (bool vertex_stage : {false, true}) {
        for (const auto &binding : {different.binding(), opaque.binding(), mutable_buffer.binding()}) {
            auto invalid = pass;
            auto &bindings = vertex_stage ? invalid.draws[0].vertex_resources : invalid.draws[0].fragment_resources;
            bindings[0] = binding;
            auto command = require(backend->encode(std::move(invalid)));
            auto result = command->validate(device.id());
            if (result || result.error().code != ErrorCode::invalid_binding)
                throw std::runtime_error{"raster command accepted incompatible specialization bindings"};
            CommandEncoder encoder;
            if (!encoder.append_extension(command)) throw std::runtime_error{"extension recording failed"};
            auto stream = require(device.default_stream());
            auto submitted = stream.submit(std::move(encoder));
            if (submitted || submitted.error().code != ErrorCode::invalid_binding)
                throw std::runtime_error{"submission bypassed immutable validation"};
        }
    }
    auto command = require(backend->encode(pass));
    CommandEncoder encoder;
    if (!encoder.append_extension(command)) throw std::runtime_error{"equivalent bindings failed extension recording"};
    auto missing = pass;
    missing.draws[0].fragment_resources.clear();
    if (validate_render_pass(missing, device.id())) throw std::runtime_error{"missing raster bindings accepted"};
    auto extra = pass;
    extra.draws[0].fragment_resources.push_back(equivalent.binding());
    (void)render_pass_resource_usages(extra);
    if (validate_render_pass(extra, device.id())) throw std::runtime_error{"extra raster bindings accepted"};
}
} // namespace runes::tests
