#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#include <runes/runtime/kernel.hpp>
#include <runes/dsl/tile.hpp>
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#include <runes/runtime/rhi/completion_source.hpp>
#include <iostream>
#include <bit>
#include <cmath>
#include <limits>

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
using Builder = dsl::detail::Recorder;
ir::NodeId u32(Builder &b, std::uint32_t value) { return b.literal(runes::type_of<std::uint32_t>(), {value, 0, 0, 0}); }

void dynamic_signature(const Device &device) {
    auto function = std::make_shared<ast::Function>();
    function->blocks.push_back({.id = 0});
    Builder b{function};
    for (unsigned i = 0; i < 16; ++i)
        function->parameters.push_back(
            {"input", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::read});
    function->parameters.push_back(
        {"output", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::write});
    auto index = b.builtin(ast::ExpressionKind::dispatch_id, 0);
    auto block = b.create_block();
    b.append_statement({.kind = ast::StatementKind::if_,
                        .operands = {b.binary(runes::BinaryOp::less, index, u32(b, 9), runes::type_of<bool>())},
                        .body = block});
    b.push_block(block);
    auto result = b.literal(runes::type_of<float>(), {});
    for (unsigned i = 0; i < 16; ++i)
        result = b.binary(runes::BinaryOp::add, result, b.buffer_read(i, index, runes::type_of<float>(), {}),
                          runes::type_of<float>());
    b.buffer_write(16, index, result, {});
    b.pop_block();
    auto kernel = require(Kernel::create(b.recording()));
    check(kernel.parameter_count() == 17, "runtime signature lost parameters");
    auto pipeline = require(device.compile(kernel));
    auto input = device.create_uninitialized_buffer<float>(9), output = device.create_uninitialized_buffer<float>(9);
    const auto zeros = require(device.create_buffer<float>(3).download());
    check(std::all_of(zeros.begin(), zeros.end(), [](float v) { return v == 0.f; }),
          "ordinary buffers lost zero initialization");
    std::vector<rhi::ResourceBinding> bindings(16, input.binding());
    bindings.push_back(output.binding());
    check(!pipeline.bind(std::span{bindings}.first(16)), "wrong runtime arity was accepted");
    std::vector<float> values(9, 2.f);
    CommandEncoder encoder;
    require(encoder.upload(input, std::span<const float>{values}));
    require(encoder.dispatch(require(pipeline.bind(bindings)), {32, 1, 1}));
    auto readback = require(encoder.download(output));
    auto submitted = require(device.submit(std::move(encoder)));
    require(submitted.wait());
    for (auto value : require(readback.wait())) check(value == 32.f, "runtime resources did not bind");
}

void tile_dot(const Device &device) {
    auto function = std::make_shared<ast::Function>();
    function->blocks.push_back({.id = 0});
    function->parameters = {
        {"a", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::read},
        {"b", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::read},
        {"out", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::write}};
    Builder b{function};
    tile::Builder t{b, 32};
    auto mask = t.splat(b.literal(runes::type_of<bool>(), {1, 0, 0, 0}), {});
    auto ai = t.reshape(t.arange(0, 12), {3, 4}), bi = t.reshape(t.arange(0, 20), {4, 5});
    auto zero = b.literal(runes::type_of<float>(), {});
    auto av = t.load(ai, mask, zero, 0, true);
    auto bv = t.load(bi, mask, zero, 1, true);
    auto result = t.local(t.dot(av, bv));
    auto offsets = t.reshape(t.arange(0, 15), {3, 5});
    t.store(offsets, result, mask, 2);
    check(function->private_allocations.empty() && function->shared_allocations.empty() && function->tile_dots.empty(),
          "DSL expanded Tile operations before translation");
    auto executable = require(ir::lower_entry(function)).function;
    const auto native = tile::recognize_native_matmul(t.function(), *function);
    check(native && native->m == 3 && native->n == 5 && native->k == 4, "native tile proof lost complete dot");
    auto modified = t.function();
    for (auto &node : modified.nodes)
        if (node.op == tile::Op::load) node.fp16_storage = false;
    check(!tile::recognize_native_matmul(modified, *function), "FP32 dot incorrectly selects FP16 native arithmetic");
    modified = t.function();
    modified.nodes.front().block = 99;
    check(!tile::recognize_native_matmul(modified, *function), "conditional dot bypasses uniformity validation");
#ifdef RUNES_TEST_MSL
    const codegen::MslOptions native_options{.native_tile_matmul = true, .threadgroup_size = 32};
    const auto native_msl = require(codegen::compile_msl(*executable, native_options));
    check(native_msl.uses_tile_matmul && native_msl.source.find("simdgroup_multiply_accumulate") != std::string::npos,
          "MSL did not retain the native dot and its tail padding");
#endif
    auto portable_function = *executable;
    portable_function.tile_dots.front().fp16_inputs = false;
#ifdef RUNES_TEST_MSL
    check(!require(codegen::compile_msl(portable_function, native_options)).uses_tile_matmul,
          "native dot quantized FP32 operands without FP16 provenance");
#endif
    check(ir::stable_hash(portable_function) != ir::stable_hash(*executable),
          "dot provenance was omitted from cache identity");
#ifdef RUNES_TEST_MSL
    check(!require(codegen::compile_msl(*executable,
                                        {.native_tile_matmul = true, .threadgroup_size = 32, .max_shared_bytes = 128}))
               .uses_tile_matmul,
          "native dot exceeded its shared-memory budget");
#endif
#ifdef RUNES_TEST_SPIRV
    codegen::SpirvOptions spirv_options;
    spirv_options.native_tile_matmul = codegen::SpirvOptions::TileMatmulMode{16, 16, 16, 32, 32, 32768};
    const auto native_spirv = require(codegen::compile_spirv(*executable, spirv_options));
    check(native_spirv.uses_tile_matmul &&
              native_spirv.assembly.find("OpCooperativeMatrixMulAddKHR") != std::string::npos,
          "SPIR-V did not emit a validated cooperative dot");
    check(!require(codegen::compile_spirv(portable_function, spirv_options)).uses_tile_matmul,
          "SPIR-V quantized unproven FP32 inputs");
#endif
    auto invalid_function = *executable;
    invalid_function.tile_dots.front().shared_a = UINT32_MAX;
    check(!ir::validate(invalid_function), "invalid tile dot storage was accepted");
    auto kernel = require(Kernel::create(b.recording()));
    auto pipeline = require(device.compile(kernel));
    auto wrong_layout = *executable;
    wrong_layout.block_size = ThreadgroupSize::one(16);
    check(!device.compile(require(Kernel::create(std::move(wrong_layout)))),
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
    check(pipeline.block_size() == ThreadgroupSize::one(32), "tile dot lost its recorded layout group");
    check(!encoder.dispatch(require(pipeline.bind(bindings)), {16, 1, 1}),
          "tile dot accepted a partial workgroup");
    require(encoder.dispatch(require(pipeline.bind(bindings)), {32, 1, 1}));
    auto readback = require(encoder.download(output));
    require(require(device.submit(std::move(encoder))).wait());
    const auto values = require(readback.wait());
    for (unsigned m = 0; m < 3; ++m)
        for (unsigned n = 0; n < 5; ++n) {
            float expected = 0;
            for (unsigned k = 0; k < 4; ++k) expected += aa[m * 4 + k] * bvalues[k * 5 + n];
            check(values[m * 5 + n] == expected, "blocked dot differs from independent reference");
        }
    check(t.function().dump().find("tile.dot") != std::string::npos, "tile dump omitted dot");
    check(runes::type_of<float4>().lanes == 4, "tile lowering changed scalar/vector type contract");
}
void failed_event_dependency(const Device &device) {
    auto data = device.create_buffer<float>(1);
    const std::array value{1.f};
    rhi::CompletionSource source{require(device.implementation()->create_completion_source())};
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
    auto function = std::make_shared<ast::Function>();
    function->blocks.push_back({.id = 0});
    function->parameters = {
        {"out", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::write}};
    Builder b{function};
    tile::Builder t{b, 4};
    const auto mask = t.splat(b.literal(runes::type_of<bool>(), {1, 0, 0, 0}), {});
    const auto local = t.local(t.arange(0, 4));
    const auto alias = t.reshape(local, {2, 2});
    auto store = [&](unsigned offset, tile::ValueId value) {
        const auto shape = t.value(value).shape;
        unsigned size = 1;
        for (const auto extent : shape) size *= extent;
        t.store(t.reshape(t.arange(offset, offset + size), shape), value, mask, 0);
    };
    store(0, t.reduce(alias, 1, false));
    t.assign(local, t.splat(u32(b, 10), {4}));
    store(2, t.reduce(alias, 1, false));
    store(4, t.binary(runes::BinaryOp::add, alias, t.splat(u32(b, 0), {2, 2})));
    // Re-entering a collective must read the current allocation on every iteration.
    const auto counter = b.append_node({.kind = ast::ExpressionKind::local, .type = runes::type_of<std::uint32_t>()});
    const auto body = b.create_block();
    b.append_statement(
        {.kind = ast::StatementKind::for_, .operands = {counter, u32(b, 0), u32(b, 2), u32(b, 1)}, .body = body});
    b.push_block(body);
    store(8, t.reduce(alias, 1, false));
    t.assign(alias, t.splat(u32(b, 7), {2, 2}));
    b.pop_block();
    store(10, t.reduce(local, 0, false));
    auto output = device.create_buffer<std::uint32_t>(11);
    auto pipeline = require(device.compile(require(Kernel::create(b.recording()))));
    std::array bindings{output.binding()};
    CommandEncoder commands;
    require(commands.dispatch(require(pipeline.bind(bindings)), 4u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()) == std::vector<std::uint32_t>{1, 5, 20, 20, 10, 10, 10, 10, 14, 14, 28},
          "reshape collectives and elementwise reads disagree after storage assignment");
}
void first_collective_in_loop(const Device &device) {
    auto function = std::make_shared<ast::Function>();
    function->blocks.push_back({.id = 0});
    function->parameters = {
        {"out", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::write}};
    Builder b{function};
    tile::Builder t{b, 4};
    // Full-shape operands add no broadcast barriers that could hide a missing
    // read/write barrier at the first lexical collective in this loop.
    const auto mask = t.splat(b.literal(runes::type_of<bool>(), {1, 0, 0, 0}), {2, 2});
    const auto source = t.local(t.reshape(t.arange(0, 4), {2, 2}));
    const auto counter = b.append_node({.kind = ast::ExpressionKind::local, .type = runes::type_of<std::uint32_t>()});
    const auto body = b.create_block();
    b.append_statement(
        {.kind = ast::StatementKind::for_, .operands = {counter, u32(b, 0), u32(b, 2), u32(b, 1)}, .body = body});
    b.push_block(body);
    const auto transposed = t.transpose(source);
    const auto offset = b.binary(runes::BinaryOp::multiply, counter, u32(b, 4), runes::type_of<std::uint32_t>());
    t.store(t.reshape(t.arange(0, 4), {2, 2}), transposed, mask, 0, offset);
    t.assign(source, t.binary(runes::BinaryOp::add, source, t.splat(u32(b, 1), {2, 2})));
    b.pop_block();
    auto output = device.create_buffer<std::uint32_t>(8);
    auto pipeline = require(device.compile(require(Kernel::create(b.recording()))));
    std::array bindings{output.binding()};
    CommandEncoder commands;
    require(commands.dispatch(require(pipeline.bind(bindings)), 4u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()) == std::vector<std::uint32_t>{0, 2, 1, 3, 1, 3, 2, 4},
          "loop iteration overwrote transfer scratch before the previous collective finished reading");
}
void mixed_tile_layouts(const Device &device) {
    for (bool narrow_first : {false, true}) {
        auto function = std::make_shared<ast::Function>();
        function->parameters = {{"output", ParameterKind::buffer, type_of<std::uint32_t>(), ResourceAccess::write}};
        Builder b{function};
        const auto lane = b.builtin(ast::ExpressionKind::thread_id, 0);
        const auto write_lanes = [&](std::uint32_t width, std::uint32_t base) {
            tile::Builder t{b, width};
            const auto offsets = t.arange(base, base + 5);
            const auto lanes = t.splat(lane, {5});
            const auto mask = t.splat(b.literal(type_of<bool>(), {1}), {5});
            t.store(offsets, lanes, mask, 0);
        };
        if (narrow_first) write_lanes(2, 0);
        write_lanes(4, 5);
        if (!narrow_first) write_lanes(2, 0);
        [[maybe_unused]] tile::Builder unused{b, 8};
        auto pipeline = require(device.compile(require(Kernel::create(b.recording()))));
        check(pipeline.block_size() == ThreadgroupSize::one(4), "tile block size depends on builder order");
        auto output = device.create_buffer<std::uint32_t>(10);
        const std::array bindings{output.binding()};
        CommandEncoder commands;
        require(commands.dispatch(require(pipeline.bind(bindings)), 4u));
        require(require(device.submit(std::move(commands))).wait());
        check(require(output.download()) == std::vector<std::uint32_t>{0, 1, 0, 1, 0, 0, 1, 2, 3, 0},
              "mixed tile layouts lost lanes or allowed extra lanes to write the next slot");
    }

    Builder b;
    b.set_block_size(ThreadgroupSize::one(2), {});
    tile::Builder t{b, 4};
    (void)t.arange(0, 4);
    const auto incompatible = ir::lower_entry(b.function_ptr());
    check(!incompatible && incompatible.error().code == ErrorCode::invalid_binding,
          "tile builder overrode or accepted an incompatible explicit block size");
}
void tile_operations(const Device &device) {
    auto function = std::make_shared<ast::Function>();
    function->parameters = {{"input", ParameterKind::buffer, type_of<float>(), ResourceAccess::read},
                            {"output", ParameterKind::buffer, type_of<float>(), ResourceAccess::write},
                            {"integer", ParameterKind::buffer, type_of<std::uint32_t>(), ResourceAccess::write}};
    Builder b{function};
    tile::Builder t{b, 4};
    const auto offsets = t.arange(0, 4);
    const auto mask = t.splat(b.literal(type_of<bool>(), {1}), {4});
    const auto zero = b.literal(type_of<float>(), {});
    const auto values = t.load(offsets, mask, zero, 0);
    tile::Builder single_lane{b, 1};
    const auto final_index = single_lane.arange(10, 11);
    const auto final_value = single_lane.splat(b.literal(type_of<float>(), {std::bit_cast<std::uint32_t>(42.f)}), {1});
    const auto final_mask = single_lane.splat(b.literal(type_of<bool>(), {1}), {1});
    const auto roots = t.intrinsic(IntrinsicOp::sqrt, values);
    const auto negative = t.unary(UnaryOp::negate, roots);
    const auto three = t.splat(b.literal(type_of<float>(), {std::bit_cast<std::uint32_t>(3.f)}), {4});
    const auto selected = t.select(t.binary(BinaryOp::less, roots, three), negative, values);
    t.store(offsets, selected, mask, 1);
    const auto one_mask = t.splat(b.literal(type_of<bool>(), {1}), {1});
    t.store(t.arange(4, 5), t.reduce(values, 0, true), one_mask, 1);
    t.store(t.arange(5, 6), t.reduce(values, 0, false), one_mask, 1);
    const auto no = t.splat(b.literal(type_of<bool>(), {}), {4});
    const auto fill = b.literal(type_of<float>(), {std::bit_cast<std::uint32_t>(7.f)});
    const auto masked = t.load(t.arange(100, 104), no, fill, 0);
    t.store(t.arange(6, 10), masked, mask, 1);
    t.store(offsets, t.cast(roots, type_of<std::uint32_t>()), mask, 2);
    single_lane.store(final_index, final_value, final_mask, 1);
    auto input = require(device.create_buffer<float>(std::array{1.f, 4.f, 9.f, 16.f}));
    auto output = device.create_buffer<float>(11);
    auto integer = device.create_buffer<std::uint32_t>(4);
    auto kernel = require(Kernel::create(b.recording()));
    auto pipeline = require(device.compile(kernel));
    const std::array bindings{input.binding(), output.binding(), integer.binding()};
    CommandEncoder commands;
    require(commands.dispatch(require(pipeline.bind(bindings)), 4u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()) == std::vector<float>{-1, -2, 9, 16, 16, 30, 7, 7, 7, 7, 42},
          "Tile arithmetic, select, reductions or masked out-of-bounds load changed");
    check(require(integer.download()) == std::vector<std::uint32_t>{1, 2, 3, 4}, "Tile cast changed");
}
void tile_special_values(const Device &device) {
    auto function = std::make_shared<ast::Function>();
    function->parameters = {{"input", ParameterKind::buffer, type_of<float>(), ResourceAccess::read},
                            {"output", ParameterKind::buffer, type_of<float>(), ResourceAccess::write}};
    Builder b{function};
    tile::Builder t{b, 4};
    const auto offsets = t.arange(0, 4);
    const auto mask = t.splat(b.literal(type_of<bool>(), {1}), {4});
    const auto values = t.load(offsets, mask, b.literal(type_of<float>(), {}), 0);
    t.store(offsets, values, mask, 1);
    const auto scalar_mask = t.splat(b.literal(type_of<bool>(), {1}), {1});
    t.store(t.arange(4, 5), t.reduce(values, 0, true), scalar_mask, 1);
    t.store(t.arange(5, 6), t.reduce(values, 0, false), scalar_mask, 1);
    auto input = require(device.create_buffer<float>(std::array{-0.f, std::numeric_limits<float>::infinity(),
                                                                std::numeric_limits<float>::quiet_NaN(),
                                                                -std::numeric_limits<float>::infinity()}));
    auto output = device.create_buffer<float>(6);
    auto pipeline = require(device.compile(require(Kernel::create(b.recording()))));
    const std::array bindings{input.binding(), output.binding()};
    CommandEncoder commands;
    require(commands.dispatch(require(pipeline.bind(bindings)), 4u));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(output.download());
    check(std::bit_cast<std::uint32_t>(result[0]) == 0x80000000u && std::isinf(result[1]) && result[1] > 0 &&
              std::isnan(result[2]) && std::isinf(result[3]) && result[3] < 0 && std::isnan(result[4]) &&
              std::isnan(result[5]),
          "Tile lowering changed NaN, infinity or negative-zero behavior");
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
        mixed_tile_layouts(*device);
        tile_operations(*device);
        tile_special_values(*device);
        failed_event_dependency(*device);
        std::cout << "recorded signatures, tile lowering and event dependencies passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
