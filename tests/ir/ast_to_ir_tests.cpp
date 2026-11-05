#include <runes/ast.hpp>
#include <runes/ir/translators/ast2ir.hpp>
#include <runes/backends/interpreter.hpp>
#include <array>
#include <iostream>
#include <stdexcept>

using namespace runes;
struct SwapPair {
    std::uint32_t left, right;
};
RUNES_STRUCT(SwapPair, left, right);
namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
}
void dispatch(const Device &device, const ir::Function &function,
              std::span<const runes::detail::ResourceBinding> bindings, bool optimize) {
    auto pipeline = require(device.compile(require(Kernel::create(function)), {.optimize_ir = optimize}));
    CommandEncoder commands;
    require(commands.dispatch(require(pipeline.bind(bindings)), 1u, 1u));
    require(require(device.submit(std::move(commands))).wait());
}
void call_snapshots(const Device &device) {
    const auto type = type_of<std::uint32_t>();
    auto child = std::make_shared<ast::Function>();
    ast::FunctionBuilder callee{child};
    callee.set_callable({type, type});
    auto reference = callee.add_value_parameter(type, true);
    auto before = callee.definition(type, reference);
    auto one = callee.literal(type, {1});
    callee.assign(reference, callee.binary(BinaryOp::add, reference, one, type), {});
    callee.return_values({before, reference});
    auto source = std::make_shared<ast::Function>();
    source->parameters.push_back({"output", ParameterKind::buffer, type, ResourceAccess::write});
    ast::FunctionBuilder builder{source};
    auto value = builder.local(type, builder.literal(type, {4}), {});
    auto first = builder.call(child, {{ast::PassingMode::reference, value}});
    auto second = builder.call(child, {{ast::PassingMode::reference, value}});
    builder.assign(value, builder.literal(type, {100}), {});
    std::array values{first[0], first[1], second[0], second[1], value};
    for (unsigned i = 0; i < values.size(); ++i) builder.buffer_write(0, builder.literal(type, {i}), values[i], {});
    const auto source_hash = ast::stable_hash(*source);
    auto description = require(ir::describe_entry(source));
    check(description.function->blocks.empty() && description.diagnostics.recorded.functions == 2,
          "description expanded the graph or lost shared Callable identity");
    for (bool specialize : {false, true}) {
        auto lowered = require(ir::lower_entry(source, {.specialize_calls = specialize}));
        require(ir::validate(*lowered.function));
        check(ast::stable_hash(*source) == source_hash, "lowering mutated its immutable source");
        check(lowered.diagnostics.expansion_sources.size() == 2, "expansion lost source contributions");
        for (bool optimize : {false, true}) {
            auto output = device.create_buffer<std::uint32_t>(5);
            std::array bindings{output.binding()};
            dispatch(device, *lowered.function, bindings, optimize);
            check(require(output.download()) == std::vector<std::uint32_t>({4, 5, 5, 6, 100}),
                  "call results lost their statement-time snapshots");
        }
    }
}
void symbolic_capture_layout(const Device &device) {
    const auto type = type_of<std::uint32_t>();
    auto child = std::make_shared<ast::Function>();
    ast::FunctionBuilder callee{child};
    callee.set_callable({type});
    auto captured = callee.add_capture({"input", ParameterKind::buffer, type, ResourceAccess::read});
    auto zero = callee.literal(type, {});
    callee.return_values({callee.buffer_read(captured, zero, type, {})});
    auto source = std::make_shared<ast::Function>();
    source->parameters.push_back({"output", ParameterKind::buffer, type, ResourceAccess::write});
    ast::FunctionBuilder builder{source};
    auto a = builder.add_capture({"a", ParameterKind::buffer, type, ResourceAccess::read});
    auto b = builder.add_capture({"b", ParameterKind::buffer, type, ResourceAccess::read});
    auto x = builder.call(child, {}, {a})[0];
    auto y = builder.call(child, {}, {b})[0];
    builder.buffer_write(0, builder.literal(type, {}), builder.binary(BinaryOp::add, x, y, type), {});
    ir::EntryLayout layout{{source->parameters[0], source->parameters[1]}, {0, 1, 1}, {1, 1}};
    auto lowered = require(ir::lower_entry(source, {.layout = &layout}));
    check(lowered.function->parameters.size() == 2 && lowered.layout.capture_indices == layout.capture_indices,
          "symbolic capture aliases changed the entry layout");
    auto input = device.create_buffer<std::uint32_t>(1), output = device.create_buffer<std::uint32_t>(1);
    require(input.upload(std::array<std::uint32_t, 1>{21}));
    std::array bindings{output.binding(), input.binding()};
    dispatch(device, *lowered.function, bindings, false);
    check(require(output.download())[0] == 42, "transitive capture slots were bound incorrectly");
    auto incompatible = layout;
    incompatible.parameters[1].access = ResourceAccess::write;
    check(!ir::lower_entry(source, {.layout = &incompatible}), "incompatible capture access was accepted");
    incompatible = layout;
    incompatible.parameter_indices[1] = 9;
    check(!ir::describe_entry(source, &incompatible), "invalid entry parameter mapping was accepted");
}
void aggregate_aliases(const Device &device) {
    const auto scalar = type_of<std::uint32_t>(), pair = type_of<SwapPair>();
    auto child = std::make_shared<ast::Function>();
    ast::FunctionBuilder callee{child};
    callee.set_callable({pair, pair});
    auto reference = callee.add_value_parameter(pair, true);
    auto before = callee.definition(pair, reference);
    auto swapped = callee.literal(pair, {});
    swapped = callee.insert_field(swapped, 0, callee.field(reference, 1));
    swapped = callee.insert_field(swapped, 1, callee.field(reference, 0));
    callee.assign(reference, swapped, {});
    callee.return_values({before, reference});
    auto source = std::make_shared<ast::Function>();
    source->parameters.push_back({"output", ParameterKind::buffer, scalar, ResourceAccess::write});
    ast::FunctionBuilder builder{source};
    auto initial = builder.literal(pair, {});
    initial = builder.insert_field(initial, 0, builder.literal(scalar, {7}));
    initial = builder.insert_field(initial, 1, builder.literal(scalar, {9}));
    auto local = builder.local(pair, initial, {});
    auto results = builder.call(child, {{ast::PassingMode::reference, local}});
    for (unsigned i = 0; i != 4; ++i)
        builder.buffer_write(0, builder.literal(scalar, {i}), builder.field(results[i / 2], i % 2), {});
    auto lowered = require(ir::lower_entry(source));
    for (bool optimize : {false, true}) {
        auto output = device.create_buffer<std::uint32_t>(4);
        std::array bindings{output.binding()};
        dispatch(device, *lowered.function, bindings, optimize);
        check(require(output.download()) == std::vector<std::uint32_t>({7, 9, 9, 7}),
              "aggregate lowering changed overlapping assignments or return snapshots");
    }
}
void tile_calls(const Device &device) {
    const auto type = type_of<std::uint32_t>();
    auto child = std::make_shared<ast::Function>();
    child->parameters.push_back({"output", ParameterKind::buffer, type, ResourceAccess::write});
    child->tiles.group_size = 1;
    ast::FunctionBuilder callee{child};
    callee.set_callable({type_of<SwapPair>()});
    callee.add_resource_parameter(0);
    const auto input = callee.add_value_parameter(type, false);
    const auto offset = callee.add_value_parameter(type, false);
    const auto tile_value = tile::append(callee, {.op = tile::Op::splat, .shape = {1, 1}, .scalar = input});
    const auto transposed = tile::append(callee, {.op = tile::Op::transpose, .operands = {tile_value}});
    const auto indices = tile::append(callee, {.op = tile::Op::splat, .shape = {1, 1}, .scalar = offset});
    const auto true_value = callee.literal(type_of<bool>(), {1});
    const auto mask = tile::append(callee, {.op = tile::Op::splat, .shape = {1, 1}, .scalar = true_value});
    (void)tile::append(callee, {.op = tile::Op::store, .operands = {indices, transposed, mask}, .parameter = 0});
    auto pair = callee.literal(type_of<SwapPair>(), {});
    pair = callee.insert_field(pair, 0, input);
    pair = callee.insert_field(pair, 1, callee.binary(BinaryOp::add, input, callee.literal(type, {1}), type));
    callee.return_values({pair});
    auto source = std::make_shared<ast::Function>();
    source->parameters = child->parameters;
    ast::FunctionBuilder builder{source};
    for (unsigned i = 0; i < 2; ++i) {
        const auto returned = builder.call(child, {{ast::PassingMode::resource, ast::invalid_expr, 0},
                                                   {ast::PassingMode::value, builder.literal(type, {5 + 4 * i})},
                                                   {ast::PassingMode::value, builder.literal(type, {i})}})[0];
        builder.buffer_write(0, builder.literal(type, {i + 2}), builder.field(returned, 1), {});
    }
    const auto hash = ast::stable_hash(*source);
    for (bool optimize : {false, true}) {
        auto lowered = require(ir::lower_entry(source));
        auto output = device.create_buffer<std::uint32_t>(4);
        const std::array bindings{output.binding()};
        dispatch(device, *lowered.function, bindings, optimize);
        check(require(output.download()) == std::vector<std::uint32_t>{5, 9, 6, 10},
              "Tile expansion changed shared Callable resources, formals or aggregate return values");
        check(ast::stable_hash(*source) == hash && child->private_allocations.empty(),
              "Tile expansion mutated its shared source Callable");
    }
}
} // namespace
int main() {
    try {
        auto device = interpreter::create_device();
        call_snapshots(device);
        symbolic_capture_layout(device);
        aggregate_aliases(device);
        tile_calls(device);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
