#include <runes/ast.hpp>
#include <iostream>
#include <stdexcept>

using namespace runes;
struct MixedUniformity {
    std::uint32_t stable, lane;
};
RUNES_STRUCT(MixedUniformity, stable, lane);
namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}
void valid(const ast::Function &function) {
    if (auto result = ast::validate(function); !result) throw std::runtime_error{result.error().describe()};
}
std::shared_ptr<ast::Function> pair_function() {
    auto function = std::make_shared<ast::Function>();
    ast::FunctionBuilder builder{function};
    builder.set_callable({type_of<float>(), type_of<float>()});
    auto value = builder.add_value_parameter(type_of<float>(), false);
    auto negative = builder.unary(UnaryOp::negate, value, type_of<float>());
    builder.return_values({value, negative});
    valid(*function);
    return function;
}
void calls_and_returns() {
    auto pair = pair_function();
    auto entry = std::make_shared<ast::Function>();
    ast::FunctionBuilder builder{entry};
    auto one = builder.literal(type_of<float>(), {0x3f800000u});
    auto first = builder.call(pair, {{ast::PassingMode::value, one}});
    auto second = builder.call(pair, {{ast::PassingMode::value, first[0]}});
    (void)second;
    valid(*entry);
    check(entry->calls.size() == 2 && entry->calls[0].callee == entry->calls[1].callee,
          "shared Callable identity was lost");
    check(entry->block(0).statements[0].kind == ast::StatementKind::call, "call has no explicit statement");
    check(pair->block(0).statements.back().kind == ast::StatementKind::return_values,
          "multiple return has no explicit statement");
    const auto hash = ast::stable_hash(*entry);
    auto relocated = *entry;
    relocated.nodes[0].location.file = "another/source.cpp";
    relocated.calls[0].location.line = 400;
    relocated.calls[0].callee = std::make_shared<ast::Function>(*pair);
    check(ast::stable_hash(relocated) == hash, "AST hash contains addresses or source locations");
    relocated.calls[0].arguments[0].node = first[1];
    check(ast::stable_hash(relocated) != hash, "AST hash omitted call operands");
    auto malformed = *entry;
    malformed.block(0).statements[0].index = 99;
    check(!ast::validate(malformed), "invalid call payload was accepted");
    malformed = *entry;
    malformed.block(0).statements.back() = malformed.block(0).statements.front();
    check(!ast::validate(malformed), "duplicate call payload was accepted");
    malformed = *entry;
    malformed.calls[0].arguments[0].mode = ast::PassingMode::reference;
    check(!ast::validate(malformed), "wrong argument passing mode was accepted");
    malformed = *pair;
    malformed.returns[0].values.pop_back();
    check(!ast::validate(malformed), "wrong return arity was accepted");
    malformed = *pair;
    malformed.blocks[0].statements.clear();
    check(!ast::validate(malformed), "unattached return payload was accepted");
}
void captures() {
    auto callee = std::make_shared<ast::Function>();
    ast::FunctionBuilder child{callee};
    child.set_callable({type_of<float>()});
    auto slot = child.add_capture({"input", ParameterKind::buffer, type_of<float>(), ResourceAccess::read});
    auto zero = child.literal(type_of<std::uint32_t>(), {});
    auto value = child.buffer_read(slot, zero, type_of<float>(), {});
    child.return_values({value});
    valid(*callee);
    auto entry = std::make_shared<ast::Function>();
    ast::FunctionBuilder builder{entry};
    auto parent_slot = builder.add_capture({"input", ParameterKind::buffer, type_of<float>(), ResourceAccess::read});
    (void)builder.call(callee, {}, {parent_slot});
    valid(*entry);
    auto invalid = *entry;
    invalid.calls[0].capture_parameters.clear();
    check(!ast::validate(invalid), "incomplete capture mapping was accepted");
    invalid = *entry;
    invalid.parameters[0].access = invalid.captures[0].descriptor.access = ResourceAccess::write;
    check(!ast::validate(invalid), "incompatible capture access was accepted");
}
void validation_membership() {
    auto function = std::make_shared<ast::Function>();
    ast::FunctionBuilder builder{function};
    for (unsigned i = 0; i != 65; ++i)
        (void)builder.add_capture({"input", ParameterKind::buffer, type_of<float>(), ResourceAccess::read});
    valid(*function);
    auto invalid = *function;
    invalid.captures.back().parameter_index = 0;
    check(!ast::validate(invalid), "duplicate capture slot was accepted");
    invalid = *function;
    invalid.captures.back().parameter_index = 65;
    check(!ast::validate(invalid), "out-of-range capture slot was accepted");

    auto pair = pair_function();
    pair->formals.push_back(pair->formals[0]);
    check(!ast::validate(*pair), "duplicate value formal was accepted");
    pair->formals.back().node = static_cast<ast::ExprId>(pair->nodes.size());
    check(!ast::validate(*pair), "out-of-range value formal was accepted");

    const auto condition = builder.literal(type_of<bool>(), {1});
    builder.append_statement({.kind = ast::StatementKind::if_, .operands = {condition}, .body = 0});
    const auto cycle = ast::validate(*function);
    check(!cycle && cycle.error().message.find("cycle") != std::string::npos, "block cycle was accepted");
}
void references_and_recursion() {
    auto callee = std::make_shared<ast::Function>();
    ast::FunctionBuilder child{callee};
    child.set_callable({});
    auto reference = child.add_value_parameter(type_of<float>(), true);
    child.assign(reference, child.literal(type_of<float>(), {}), {});
    child.return_values({});
    valid(*callee);
    auto entry = std::make_shared<ast::Function>();
    ast::FunctionBuilder builder{entry};
    auto local = builder.local(type_of<float>(), {}, {});
    (void)builder.call(callee, {{ast::PassingMode::reference, local}});
    valid(*entry);
    auto invalid = *callee;
    invalid.node(reference).immutable = true;
    check(!ast::validate(invalid), "immutable reference formal was accepted");
    auto recursive = std::make_shared<ast::Function>();
    ast::FunctionBuilder recursion{recursive};
    recursion.set_callable({});
    (void)recursion.call(recursive, {});
    auto result = ast::validate(*recursive);
    recursive->calls.clear(); // Release the deliberately malformed cycle.
    check(!result && result.error().message.find("recursive") != std::string::npos,
          "recursive Callable graph was accepted");
}
void field_uniformity() {
    auto callee = std::make_shared<ast::Function>();
    ast::FunctionBuilder child{callee};
    child.set_callable({type_of<MixedUniformity>()});
    auto one = child.literal(type_of<std::uint32_t>(), {1});
    auto lane = child.builtin(ast::ExpressionKind::thread_id, 0);
    auto record = child.literal(type_of<MixedUniformity>(), {});
    record = child.insert_field(record, 0, one);
    record = child.insert_field(record, 1, lane);
    child.return_values({record});
    valid(*callee);
    for (std::size_t field = 0; field != 2; ++field) {
        auto entry = std::make_shared<ast::Function>();
        ast::FunctionBuilder builder{entry};
        auto returned = builder.call(callee, {})[0];
        auto value = builder.field(returned, field);
        auto one = builder.literal(type_of<std::uint32_t>(), {1});
        auto condition = builder.binary(BinaryOp::equal, value, one, type_of<bool>());
        auto arm = builder.create_block();
        builder.append_statement({.kind = ast::StatementKind::if_,
                                  .operands = {condition, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                                  .body = arm});
        builder.push_block(arm);
        builder.barrier({});
        builder.pop_block();
        auto result = ast::validate(*entry);
        check(bool(result) == (field == 0), "uniformity did not distinguish aggregate return fields");
        if (!result) check(result.error().code == ErrorCode::divergent_barrier, "wrong synchronization error");
    }
}
void tile_graph() {
    auto function = std::make_shared<ast::Function>();
    ast::FunctionBuilder builder{function};
    function->tiles.group_size = 4;
    const auto scalar = builder.literal(type_of<std::uint32_t>(), {7});
    const auto value = tile::append(builder, {.op = tile::Op::splat, .shape = {2, 2}, .scalar = scalar});
    (void)tile::append(builder, {.op = tile::Op::transpose, .operands = {value}});
    valid(*function);
    check(function->nodes.size() == 1 && function->blocks.size() == 1 && function->private_allocations.empty() &&
              function->shared_allocations.empty(),
          "Tile recording expanded scalar storage or control flow");
    check(function->blocks[0].statements[1].kind == ast::StatementKind::tile && function->tiles.nodes[1].collective,
          "Tile collective has no explicit AST operation");
    const auto hash = ast::stable_hash(*function);
    auto changed = *function;
    changed.tiles.nodes[0].location.file = "relocated.cpp";
    check(ast::stable_hash(changed) == hash, "Tile source location entered structural hash");
    changed.tiles.nodes[0].shape = {4, 1};
    check(ast::stable_hash(changed) != hash && !ast::validate(changed), "Tile shape change was not checked");
    changed = *function;
    changed.tiles.nodes[1].collective = false;
    check(!ast::validate(changed), "forged Tile collective metadata was accepted");
    changed = *function;
    changed.tiles.nodes[1].group_size = 1;
    check(!ast::validate(changed), "incompatible Tile blocked layouts were accepted");
    changed = *function;
    changed.tiles.nodes[1].statement_counts[0] = 0;
    check(!ast::validate(changed), "misplaced Tile checkpoint was accepted");
    changed = *function;
    changed.tiles.nodes[0].scalar = ast::invalid_expr;
    check(!ast::validate(changed), "invalid Tile scalar was accepted");
    changed = *function;
    changed.tiles.values[0] = 1;
    check(!ast::validate(changed), "invalid Tile value index was accepted");
    changed = *function;
    changed.blocks[0].statements[1].index = 0;
    check(!ast::validate(changed), "repeated Tile operation was accepted");
    for (bool collective : {false, true}) {
        auto entry = std::make_shared<ast::Function>();
        ast::FunctionBuilder b{entry};
        entry->tiles.group_size = 4;
        const auto lane = b.builtin(ast::ExpressionKind::thread_id, 0);
        const auto zero = b.literal(type_of<std::uint32_t>(), {});
        const auto condition = b.binary(BinaryOp::equal, lane, zero, type_of<bool>());
        const auto arm = b.create_block();
        b.append_statement({.kind = ast::StatementKind::if_, .operands = {condition}, .body = arm});
        b.push_block(arm);
        const auto v = tile::append(b, {.op = tile::Op::splat, .shape = {2, 2}, .scalar = lane});
        if (collective) (void)tile::append(b, {.op = tile::Op::transpose, .operands = {v}});
        b.pop_block();
        const auto result = ast::validate(*entry);
        check(bool(result) != collective, "Tile uniformity did not distinguish pointwise operations and collectives");
        if (!result) check(result.error().code == ErrorCode::divergent_barrier, "wrong Tile synchronization error");
    }
}
} // namespace
int main() {
    try {
        calls_and_returns();
        captures();
        validation_membership();
        references_and_recursion();
        field_uniformity();
        tile_graph();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
