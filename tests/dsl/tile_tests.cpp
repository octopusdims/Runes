#include "../common/backend_device.hpp"
#include <runes/runtime/recorded_kernel.hpp>
#include <runes/dsl/tile.hpp>
#include <runes/codegen/msl.hpp>
#ifdef RUNES_TEST_VULKAN
#include <runes/codegen/spirv.hpp>
#endif
#include <runes/runtime/rhi/completion_source.hpp>
#include <iostream>

using namespace runes;
namespace {
template <class T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
}
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
using Builder = dsl::detail::FunctionBuilder;
ir::NodeId u32(Builder &b, std::uint32_t value) { return b.literal(runes::type_of<std::uint32_t>(), {value, 0, 0, 0}); }

void dynamic_signature(const Device &device) {
    auto function = std::make_shared<ir::Function>();
    function->blocks.push_back({.id = 0});
    Builder b{function};
    for (unsigned i = 0; i < 16; ++i)
        function->parameters.push_back(
            {"input", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::read});
    function->parameters.push_back(
        {"output", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::write});
    auto index = b.builtin(ir::NodeKind::dispatch_id, 0);
    auto block = b.create_block();
    b.append_statement({.kind = ir::StatementKind::if_,
                        .operands = {b.binary(runes::BinaryOp::less, index, u32(b, 9), runes::type_of<bool>())},
                        .body = block});
    b.push_block(block);
    auto result = b.literal(runes::type_of<float>(), {});
    for (unsigned i = 0; i < 16; ++i)
        result = b.binary(runes::BinaryOp::add, result, b.buffer_read(i, index, runes::type_of<float>(), {}),
                          runes::type_of<float>());
    b.buffer_write(16, index, result, {});
    b.pop_block();
    auto kernel = require(RecordedKernel::create(b.recorded_function()));
    check(kernel.parameter_count() == 17, "runtime signature lost parameters");
    auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {32, 1, 1}}));
    auto input = device.create_uninitialized_buffer<float>(9), output = device.create_uninitialized_buffer<float>(9);
    const auto zeros = require(device.create_buffer<float>(3).download());
    check(std::all_of(zeros.begin(), zeros.end(), [](float v) { return v == 0.f; }),
          "ordinary buffers lost zero initialization");
    std::vector<detail::ResourceBinding> bindings(16, input.binding());
    bindings.push_back(output.binding());
    check(!pipeline.bind(std::span{bindings}.first(16)), "wrong runtime arity was accepted");
    std::vector<float> values(9, 2.f);
    CommandEncoder encoder;
    require(encoder.upload(input, std::span<const float>{values}));
    require(encoder.dispatch(require(pipeline.bind(bindings)), {32, 1, 1}, {32, 1, 1}));
    auto readback = require(encoder.download(output));
    auto submitted = require(device.submit(std::move(encoder)));
    require(submitted.wait());
    for (auto value : require(readback.wait())) check(value == 32.f, "runtime resources did not bind");
}

void tile_dot(const Device &device) {
    auto function = std::make_shared<ir::Function>();
    function->blocks.push_back({.id = 0});
    function->parameters = {
        {"a", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::read},
        {"b", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::read},
        {"out", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::write}};
    Builder b{function};
    tile::Lowering t{b, 32};
    auto mask = t.splat(b.literal(runes::type_of<bool>(), {1, 0, 0, 0}), {});
    auto ai = t.reshape(t.arange(0, 12), {3, 4}), bi = t.reshape(t.arange(0, 20), {4, 5});
    auto zero = b.literal(runes::type_of<float>(), {});
    auto av = t.load(
        ai, mask, zero, runes::type_of<float>(),
        [&](auto i) { return b.buffer_read(0, i, runes::type_of<float>(), {}); }, 0, true);
    auto bv = t.load(
        bi, mask, zero, runes::type_of<float>(),
        [&](auto i) { return b.buffer_read(1, i, runes::type_of<float>(), {}); }, 1, true);
    auto result = t.local(t.dot(av, bv));
    auto offsets = t.reshape(t.arange(0, 15), {3, 5});
    t.store(offsets, result, mask, [&](auto i, auto v) { b.buffer_write(2, i, v, {}); }, 2);
    const auto native = tile::recognize_native_matmul(t.ir_function(), *function);
    check(native && native->m == 3 && native->n == 5 && native->k == 4, "native tile proof lost complete dot");
    auto modified = t.ir_function();
    for (auto &node : modified.nodes)
        if (node.op == tile::Op::load) node.fp16_storage = false;
    check(!tile::recognize_native_matmul(modified, *function), "FP32 dot incorrectly selects FP16 native arithmetic");
    modified = t.ir_function();
    modified.nodes.front().block = 99;
    check(!tile::recognize_native_matmul(modified, *function), "conditional dot bypasses uniformity validation");
    const codegen::MslOptions native_options{.native_tile_matmul = true, .threadgroup_size = 32};
    const auto native_msl = require(codegen::compile_msl(*function, native_options));
    check(native_msl.uses_tile_matmul && native_msl.source.find("simdgroup_multiply_accumulate") != std::string::npos,
          "MSL did not retain the native dot and its tail padding");
    auto portable_function = *function;
    portable_function.tile_dots.front().fp16_inputs = false;
    check(!require(codegen::compile_msl(portable_function, native_options)).uses_tile_matmul,
          "native dot quantized FP32 operands without FP16 provenance");
    check(ir::stable_hash(portable_function) != ir::stable_hash(*function),
          "dot provenance was omitted from cache identity");
    check(!require(codegen::compile_msl(*function,
                                        {.native_tile_matmul = true, .threadgroup_size = 32, .max_shared_bytes = 128}))
               .uses_tile_matmul,
          "native dot exceeded its shared-memory budget");
#ifdef RUNES_TEST_VULKAN
    codegen::SpirvOptions spirv_options;
    spirv_options.native_tile_matmul = codegen::SpirvOptions::TileMatmulMode{16, 16, 16, 32, 32, 32768};
    const auto native_spirv = require(codegen::compile_spirv(*function, spirv_options));
    check(native_spirv.uses_tile_matmul &&
              native_spirv.assembly.find("OpCooperativeMatrixMulAddKHR") != std::string::npos,
          "SPIR-V did not emit a validated cooperative dot");
    check(!require(codegen::compile_spirv(portable_function, spirv_options)).uses_tile_matmul,
          "SPIR-V quantized unproven FP32 inputs");
#endif
    auto invalid_function = *function;
    invalid_function.tile_dots.front().shared_a = UINT32_MAX;
    check(!ir::validate(invalid_function), "invalid tile dot storage was accepted");
    auto kernel = require(RecordedKernel::create(b.recorded_function()));
    auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {32, 1, 1}}));
    check(!device.compile(kernel, {.initial_threadgroup = {16, 1, 1}}),
          "tile dot compile accepted a different layout group");
    auto a = device.create_buffer<float>(12), bb = device.create_buffer<float>(20),
         output = device.create_buffer<float>(15);
    std::vector<float> aa(12), bvalues(20);
    for (unsigned i = 0; i < 12; ++i) aa[i] = float(i);
    for (unsigned i = 0; i < 20; ++i) bvalues[i] = float(i);
    CommandEncoder encoder;
    require(encoder.upload(a, std::span<const float>{aa}));
    require(encoder.upload(bb, std::span<const float>{bvalues}));
    const std::array bindings{a.binding(), bb.binding(), output.binding()};
    check(!encoder.dispatch(require(pipeline.bind(bindings)), {32, 1, 1}, {16, 1, 1}),
          "tile dot dispatch changed its layout group");
    check(!encoder.dispatch(require(pipeline.bind(bindings)), {16, 1, 1}, {32, 1, 1}),
          "tile dot accepted a partial workgroup");
    require(encoder.dispatch(require(pipeline.bind(bindings)), {32, 1, 1}, {32, 1, 1}));
    auto readback = require(encoder.download(output));
    require(require(device.submit(std::move(encoder))).wait());
    const auto values = require(readback.wait());
    for (unsigned m = 0; m < 3; ++m)
        for (unsigned n = 0; n < 5; ++n) {
            float expected = 0;
            for (unsigned k = 0; k < 4; ++k) expected += aa[m * 4 + k] * bvalues[k * 5 + n];
            check(values[m * 5 + n] == expected, "blocked dot differs from independent reference");
        }
    check(t.ir_function().dump().find("tile.dot") != std::string::npos, "tile dump omitted dot");
    check(runes::type_of<float4>().lanes == 4, "tile lowering changed scalar/vector type contract");
}
void failed_event_dependency(const Device &device) {
    auto data = device.create_buffer<float>(1);
    const std::array value{1.f};
    detail::CompletionSource source{require(device.implementation()->create_completion_source())};
    auto stream = require(device.create_stream());
    require(stream.wait(source.submission().event()));
    CommandEncoder encoder;
    require(encoder.upload(data, std::span<const float>{value}));
    auto work = require(stream.submit(std::move(encoder)));
    check(!work.ready(), "explicit dependency performed a host wait or was ignored");
    source.finish(std::unexpected(Error{.message = "controlled failure"}));
    check(!work.wait(), "event failure did not propagate into the next batch");
    CommandEncoder next;
    require(next.upload(data, std::span<const float>{value}));
    require(require(stream.submit(std::move(next))).wait());
}
void reshape_storage(const Device &device) {
    auto function = std::make_shared<ir::Function>();
    function->blocks.push_back({.id = 0});
    function->parameters = {
        {"out", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::write}};
    Builder b{function};
    tile::Lowering t{b, 4};
    const auto mask = t.splat(b.literal(runes::type_of<bool>(), {1, 0, 0, 0}), {});
    const auto local = t.local(t.arange(0, 4));
    const auto alias = t.reshape(local, {2, 2});
    auto store = [&](unsigned offset, tile::ValueId value) {
        const auto shape = t.value(value).shape;
        unsigned size = 1;
        for (const auto extent : shape) size *= extent;
        t.store(t.reshape(t.arange(offset, offset + size), shape), value, mask,
                [&](auto i, auto v) { b.buffer_write(0, i, v, {}); }, 0);
    };
    store(0, t.reduce(alias, 1, false));
    t.assign(local, t.splat(u32(b, 10), {4}));
    store(2, t.reduce(alias, 1, false));
    store(4, t.binary(runes::BinaryOp::add, alias, t.splat(u32(b, 0), {2, 2})));
    // Re-entering a collective must read the current allocation on every iteration.
    const auto counter = b.append_node({.kind = ir::NodeKind::local, .type = runes::type_of<std::uint32_t>()});
    const auto body = b.create_block();
    b.append_statement({.kind = ir::StatementKind::for_,
                        .operands = {counter, u32(b, 0), u32(b, 2), u32(b, 1)}, .body = body});
    b.push_block(body);
    store(8, t.reduce(alias, 1, false));
    t.assign(alias, t.splat(u32(b, 7), {2, 2}));
    b.pop_block();
    store(10, t.reduce(local, 0, false));
    auto output = device.create_buffer<std::uint32_t>(11);
    auto pipeline = require(device.compile(require(RecordedKernel::create(b.recorded_function())),
                                           {.initial_threadgroup = {4, 1, 1}}));
    std::array bindings{output.binding()};
    CommandEncoder commands;
    require(commands.dispatch(require(pipeline.bind(bindings)), 4u, 4u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()) == std::vector<std::uint32_t>{1, 5, 20, 20, 10, 10, 10, 10, 14, 14, 28},
          "reshape collectives and elementwise reads disagree after storage assignment");
}
void first_collective_in_loop(const Device &device) {
    auto function = std::make_shared<ir::Function>();
    function->blocks.push_back({.id = 0});
    function->parameters = {
        {"out", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::write}};
    Builder b{function};
    tile::Lowering t{b, 4};
    // Full-shape operands add no broadcast barriers that could hide a missing
    // read/write barrier at the first lexical collective in this loop.
    const auto mask = t.splat(b.literal(runes::type_of<bool>(), {1, 0, 0, 0}), {2, 2});
    const auto source = t.local(t.reshape(t.arange(0, 4), {2, 2}));
    const auto counter = b.append_node({.kind = ir::NodeKind::local, .type = runes::type_of<std::uint32_t>()});
    const auto body = b.create_block();
    b.append_statement({.kind = ir::StatementKind::for_,
                        .operands = {counter, u32(b, 0), u32(b, 2), u32(b, 1)}, .body = body});
    b.push_block(body);
    const auto transposed = t.transpose(source);
    t.store(
        t.reshape(t.arange(0, 4), {2, 2}), transposed, mask,
        [&](auto i, auto value) {
            const auto offset =
                b.binary(runes::BinaryOp::multiply, counter, u32(b, 4), runes::type_of<std::uint32_t>());
            b.buffer_write(0, b.binary(runes::BinaryOp::add, i, offset, runes::type_of<std::uint32_t>()), value, {});
        },
        0);
    t.assign(source, t.binary(runes::BinaryOp::add, source, t.splat(u32(b, 1), {2, 2})));
    b.pop_block();
    auto output = device.create_buffer<std::uint32_t>(8);
    auto pipeline = require(device.compile(require(RecordedKernel::create(b.recorded_function())),
                                           {.initial_threadgroup = {4, 1, 1}}));
    std::array bindings{output.binding()};
    CommandEncoder commands;
    require(commands.dispatch(require(pipeline.bind(bindings)), 4u, 4u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()) == std::vector<std::uint32_t>{0, 2, 1, 3, 1, 3, 2, 4},
          "loop iteration overwrote transfer scratch before the previous collective finished reading");
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        dynamic_signature(*device);
        tile_dot(*device);
        reshape_storage(*device);
        first_collective_in_loop(*device);
        failed_event_dependency(*device);
        std::cout << "recorded signatures, tile lowering and event dependencies passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
