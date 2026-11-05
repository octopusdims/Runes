#include <runes/ir/passes/pipeline.hpp>
#include <runes/backends/interpreter.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <iostream>
#include <stdexcept>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
template <class T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
}
struct Fixture {
    ir::Function f;
    Fixture() { f.blocks.push_back({.id = 0}); }
    ir::NodeId node(ir::Node value) {
        value.id = static_cast<ir::NodeId>(f.nodes.size());
        f.nodes.push_back(std::move(value));
        return f.nodes.back().id;
    }
    ir::NodeId constant(std::uint32_t word) {
        return node({.kind = ir::NodeKind::constant, .type = runes::type_of<std::uint32_t>(), .immediate = {word}});
    }
    ir::NodeId binary(runes::BinaryOp op, ir::NodeId a, ir::NodeId b,
                      runes::Type type = runes::type_of<std::uint32_t>()) {
        return node({.kind = ir::NodeKind::binary,
                     .type = type,
                     .operands = {a, b, ir::invalid_node, ir::invalid_node},
                     .binary = op});
    }
    ir::NodeId cast_bits(ir::NodeId input, runes::Type type) {
        return node({.kind = ir::NodeKind::bitcast,
                     .type = type,
                     .operands = {input, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    }
    ir::NodeId local(ir::NodeId input) {
        const auto result = node({.kind = ir::NodeKind::local, .type = f.node(input).type});
        f.block(0).statements.push_back({.kind = ir::StatementKind::declare_local,
                                         .operands = {result, input, ir::invalid_node, ir::invalid_node}});
        return result;
    }
    void write(ir::NodeId index, ir::NodeId value, ir::BlockId block = 0) {
        f.block(block).statements.push_back({.kind = ir::StatementKind::buffer_write,
                                             .operands = {index, value, ir::invalid_node, ir::invalid_node},
                                             .index = 2});
    }
};

constexpr unsigned leaves = 1024;
constexpr unsigned branches = 192;
constexpr std::uint32_t multiplier = 0x9e3779b9u;

std::uint32_t oracle(std::uint32_t input) {
    // All arithmetic is explicitly unsigned modulo 2^32. The balanced tree
    // computes XOR, so a linear reduction is an independent equivalent oracle.
    std::uint32_t result = 0;
    for (unsigned i = 0; i < leaves; ++i) result ^= (input + i) * multiplier;
    return result;
}

Fixture make_fixture() {
    Fixture x;
    const auto u32 = runes::type_of<std::uint32_t>(), f32 = runes::type_of<float>();
    x.f.parameters = {{"input", runes::ParameterKind::buffer, u32, runes::ResourceAccess::read},
                      {"table", runes::ParameterKind::buffer, f32, runes::ResourceAccess::read},
                      {"output", runes::ParameterKind::buffer, u32, runes::ResourceAccess::write}};
    const auto zero = x.constant(0), one = x.constant(1), factor = x.constant(multiplier);
    const auto input = x.local(x.node({.kind = ir::NodeKind::buffer_read,
                                       .type = u32,
                                       .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                       .index = 0}));
    std::vector<ir::NodeId> level;
    for (unsigned i = 0; i < leaves; ++i)
        level.push_back(
            x.binary(runes::BinaryOp::multiply, x.binary(runes::BinaryOp::add, input, x.constant(i)), factor));
    while (level.size() > 1) {
        std::vector<ir::NodeId> next;
        for (std::size_t i = 0; i < level.size(); i += 2)
            next.push_back(x.binary(runes::BinaryOp::bit_xor, level[i], level[i + 1]));
        level = std::move(next);
    }
    // Unknown f32 conversion requests a complete origin walk. Both bitcasts
    // preserve the value; no arithmetic denormal/NaN policy is under test.
    const auto roundtrip = x.cast_bits(x.cast_bits(level.front(), f32), u32);
    const auto condition =
        x.binary(runes::BinaryOp::equal, x.binary(runes::BinaryOp::bit_and, input, one), zero, runes::type_of<bool>());
    for (unsigned i = 0; i < branches; ++i) {
        const auto yes = static_cast<ir::BlockId>(x.f.blocks.size()), no = yes + 1;
        x.f.blocks.push_back({.id = yes});
        x.f.blocks.push_back({.id = no});
        const auto output_index = x.constant(i);
        x.write(output_index, x.binary(runes::BinaryOp::bit_xor, roundtrip, x.constant(0x13579bdfu ^ i)), yes);
        x.write(output_index, x.binary(runes::BinaryOp::bit_xor, roundtrip, x.constant(0x2468ace0u ^ i)), no);
        x.f.block(0).statements.push_back(
            {.kind = ir::StatementKind::if_,
             .operands = {condition, ir::invalid_node, ir::invalid_node, ir::invalid_node},
             .body = yes,
             .else_body = no});
    }
    // This fact is read after exhaustion. It must remain runtime-backed even
    // though the ordinary exact value proof could otherwise expose a literal.
    const auto late = x.local(x.node({.kind = ir::NodeKind::buffer_read,
                                      .type = f32,
                                      .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                      .index = 1}));
    x.write(x.constant(branches), x.cast_bits(late, u32));
    return x;
}

std::vector<std::uint32_t> execute(const Device &device, std::shared_ptr<const ir::Function> function,
                                   std::uint32_t input_word) {
    const std::array input_words{input_word};
    const std::array table_words{std::bit_cast<float>(0x00800000u)};
    auto input = require(device.create_buffer<std::uint32_t>(input_words));
    auto table = require(device.create_buffer<float>(table_words));
    auto output = device.create_buffer<std::uint32_t>(branches + 1);
    auto pipeline = require(device.implementation()->compile(std::move(function), {.optimize_ir = false}));
    detail::CommandList commands;
    commands.commands.push_back(
        detail::DispatchCommand{pipeline, {input.binding(), table.binding(), output.binding()}, {1, 1, 1}, {1, 1, 1}});
    auto stream = require(device.implementation()->default_stream());
    require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
    return require(output.download());
}
} // namespace

int main() {
    try {
        auto x = make_fixture();
        require(ir::validate(x.f));
        // No loops, recursion or exit hazards: this is under the minimum 4096
        // statement-analysis budget, but repeatedly rebuilds a 3071-node
        // origin tree in child environments, exceeding 1,048,576 records.
        check(ir::measure(x.f).statements < 4096, "fixture exhausted the wrong statement budget");
        const auto original = std::make_shared<const ir::Function>(std::move(x.f));
        const std::array facts{ir::ImmutableBufferFacts{1u, runes::type_of<float>(), 1, {0x00800000u}}};
        const auto prepared = require(ir::prepare_function(original, {.immutable_buffers = facts}));
        std::size_t exhausted = 0;
        for (const auto &reason : prepared.diagnostics.optimizations.fallbacks)
            if (reason.reason == "floating-exposure-work-budget") exhausted += reason.count;
        check(exhausted == 1, "branch origin records did not reach the conservative exposure-cap fallback");
        check(std::none_of(prepared.function->nodes.begin(), prepared.function->nodes.end(),
                           [](const auto &node) {
                               return node.kind == ir::NodeKind::constant && node.type.is_scalar() &&
                                      node.immediate[0] == 0x00800000u;
                           }),
              "mid-analysis exhaustion exposed a late immutable floating literal");
        const auto device = interpreter::create_device();
        for (const auto input : {1u, 0x12345678u, 0xffffffffu}) {
            std::vector<std::uint32_t> expected;
            const auto base = oracle(input);
            for (unsigned i = 0; i < branches; ++i)
                expected.push_back(base ^ ((input & 1u ? 0x2468ace0u : 0x13579bdfu) ^ i));
            expected.push_back(0x00800000u);
            check(execute(device, original, input) == expected, "generic origin-cap fixture disagrees with oracle");
            check(execute(device, prepared.function, input) == expected,
                  "origin-cap fallback changed observable branch writes or the late table read");
        }
        std::cout << "Epoch branch exposure-cap contracts passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
