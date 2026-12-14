#include <runes/ast/function_builder.hpp>

namespace runes::ast {

FunctionBuilder::FunctionBuilder(std::shared_ptr<Function> function) : _function{std::move(function)} {
    if (!_function)
        throw BuildFailure{Error{.code = ErrorCode::invalid_program, .message = "AST builder requires a function"}};
    if (_function->blocks.empty()) _function->blocks.push_back(Block{.id = 0});
    _block_stack.push_back(_function->entry_block);
}

void FunctionBuilder::set_callable(std::vector<runes::Type> returns) {
    _function->callable = true;
    _function->return_types = std::move(returns);
}

ExprId FunctionBuilder::add_value_parameter(runes::Type type, bool reference, SourceLocation location) {
    auto node = append_node(Expression{.kind = ExpressionKind::local, .type = type, .location = std::move(location)});
    _function->node(node).immutable = !reference;
    _function->formals.push_back({reference ? PassingMode::reference : PassingMode::value, type, node, 0});
    return node;
}

void FunctionBuilder::add_resource_parameter(std::uint32_t parameter) {
    _function->formals.push_back(
        {PassingMode::resource, _function->parameters.at(parameter).element_type, invalid_expr, parameter});
}

std::vector<ExprId> FunctionBuilder::call(std::shared_ptr<const Function> callee, std::vector<CallArgument> arguments,
                                          std::vector<std::uint32_t> capture_parameters, SourceLocation location,
                                          std::optional<CallPolicy> policy) {
    if (!callee || !callee->callable)
        throw BuildFailure{Error{
            .code = ErrorCode::invalid_program, .message = "call target is not a Callable", .location = location}};
    std::vector<ExprId> results;
    results.reserve(callee->return_types.size());
    for (auto type : callee->return_types)
        results.push_back(append_node(Expression{.kind = ExpressionKind::local, .type = type, .location = location}));
    auto index = static_cast<std::uint32_t>(_function->calls.size());
    _function->calls.push_back(
        {std::move(callee), std::move(arguments), results, std::move(capture_parameters), location, policy});
    append_statement(Statement{.kind = StatementKind::call, .index = index, .location = std::move(location)});
    // Result slots are private to the invocation. Expose immutable snapshots.
    for (auto &result : results)
        result = definition(_function->node(result).type, result, _function->node(result).location);
    return results;
}

void FunctionBuilder::return_values(std::vector<ExprId> values, SourceLocation location) {
    if (!_function->callable) {
        append_statement(Statement{
            .kind = StatementKind::return_,
            .operands = {values.empty() ? invalid_expr : values.front(), invalid_expr, invalid_expr, invalid_expr},
            .location = std::move(location)});
        return;
    }
    auto index = static_cast<std::uint32_t>(_function->returns.size());
    _function->returns.push_back({std::move(values), location});
    append_statement(Statement{.kind = StatementKind::return_values, .index = index, .location = std::move(location)});
}

std::uint32_t FunctionBuilder::add_capture(Parameter descriptor) {
    const auto parameter = static_cast<std::uint32_t>(_function->parameters.size());
    _function->parameters.push_back(descriptor);
    _function->captures.push_back({std::move(descriptor), parameter});
    return parameter;
}

BlockId FunctionBuilder::current_block() const {
    if (_block_stack.empty()) {
        throw BuildFailure{Error{.code = ErrorCode::invalid_control_flow, .message = "no active IR block"}};
    }
    return _block_stack.back();
}

ExprId FunctionBuilder::append_node(Expression node) {
    node.id = static_cast<ExprId>(_function->nodes.size());
    _function->nodes.emplace_back(std::move(node));
    return _function->nodes.back().id;
}

void FunctionBuilder::append_statement(Statement statement) {
    _function->block(current_block()).statements.emplace_back(std::move(statement));
}

BlockId FunctionBuilder::create_block() {
    const auto id = static_cast<BlockId>(_function->blocks.size());
    _function->blocks.emplace_back(Block{.id = id});
    return id;
}

void FunctionBuilder::push_block(BlockId block) { _block_stack.emplace_back(block); }

void FunctionBuilder::pop_block() {
    if (_block_stack.size() <= 1u) {
        throw BuildFailure{
            Error{.code = ErrorCode::invalid_control_flow, .message = "attempted to leave the kernel entry block"}};
    }
    _block_stack.pop_back();
}

ExprId FunctionBuilder::literal(runes::Type type, std::array<std::uint32_t, 4> words, SourceLocation location) {
    return append_node(Expression{
        .kind = ExpressionKind::constant, .type = type, .immediate = words, .location = std::move(location)});
}

ExprId FunctionBuilder::local(runes::Type type, std::optional<ExprId> initial, SourceLocation location) {
    const auto id = append_node(Expression{.kind = ExpressionKind::local, .type = type, .location = location});
    append_statement(Statement{
        .kind = StatementKind::declare_local,
        .operands = {id, initial.value_or(invalid_expr), invalid_expr, invalid_expr},
        .location = std::move(location),
    });
    return id;
}

ExprId FunctionBuilder::definition(runes::Type type, ExprId initial, SourceLocation location) {
    if (initial == invalid_expr)
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "immutable definitions require an initializer",
                                 .location = location}};
    const auto id = local(type, initial, std::move(location));
    _function->node(id).immutable = true;
    return id;
}

ExprId FunctionBuilder::unary(runes::UnaryOp op, ExprId value, runes::Type type, SourceLocation location) {
    if (location.file.empty() && value < _function->nodes.size()) {
        location = _function->node(value).location;
    }
    return append_node(Expression{.kind = ExpressionKind::unary,
                                  .type = type,
                                  .operands = {value, invalid_expr, invalid_expr, invalid_expr},
                                  .unary = op,
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::binary(runes::BinaryOp op, ExprId lhs, ExprId rhs, runes::Type type, SourceLocation location) {
    if (location.file.empty() && lhs < _function->nodes.size()) {
        location = _function->node(lhs).location;
    }
    if (location.file.empty() && rhs < _function->nodes.size()) {
        location = _function->node(rhs).location;
    }
    return append_node(Expression{.kind = ExpressionKind::binary,
                                  .type = type,
                                  .operands = {lhs, rhs, invalid_expr, invalid_expr},
                                  .binary = op,
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::intrinsic(runes::IntrinsicOp op, std::array<ExprId, 4> operands, runes::Type type,
                                  SourceLocation location) {
    return append_node(Expression{.kind = ExpressionKind::intrinsic,
                                  .type = type,
                                  .operands = operands,
                                  .intrinsic = op,
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::trace(std::uint32_t parameter, ExprId origin_tmin, ExprId direction_tmax, ExprId mask,
                              bool closest, SourceLocation location) {
    const auto result =
        append_node(Expression{.kind = closest ? ExpressionKind::trace_closest : ExpressionKind::trace_occluded,
                               .type = runes::type_of<bool>(),
                               .operands = {origin_tmin, direction_tmax, mask, invalid_expr},
                               .index = parameter,
                               .location = location});
    append_statement(Statement{.kind = StatementKind::expression,
                               .operands = {result, invalid_expr, invalid_expr, invalid_expr},
                               .location = std::move(location)});
    return result;
}

ExprId FunctionBuilder::trace_result(ExprId trace, runes::TraceResultKind field, SourceLocation location) {
    const auto type = field == runes::TraceResultKind::distance      ? runes::type_of<float>()
                      : field == runes::TraceResultKind::barycentric ? runes::type_of<float2>()
                                                                     : runes::type_of<std::uint32_t>();
    return append_node(Expression{.kind = ExpressionKind::trace_result,
                                  .type = type,
                                  .operands = {trace, invalid_expr, invalid_expr, invalid_expr},
                                  .index = static_cast<std::uint32_t>(field),
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::bitcast(ExprId value, runes::Type type, SourceLocation location) {
    return append_node(Expression{.kind = ExpressionKind::bitcast,
                                  .type = type,
                                  .operands = {value, invalid_expr, invalid_expr, invalid_expr},
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::cast(ExprId value, runes::Type type, SourceLocation location) {
    if (location.file.empty() && value < _function->nodes.size()) {
        location = _function->node(value).location;
    }
    return append_node(Expression{.kind = ExpressionKind::cast,
                                  .type = type,
                                  .operands = {value, invalid_expr, invalid_expr, invalid_expr},
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::construct(runes::Type type, std::array<ExprId, 4> components, std::uint32_t count,
                                  SourceLocation location) {
    if (location.file.empty()) {
        for (std::uint32_t i = 0u; i < count && i < components.size(); ++i) {
            if (components[i] < _function->nodes.size() && !_function->node(components[i]).location.file.empty()) {
                location = _function->node(components[i]).location;
                break;
            }
        }
    }
    Expression node{
        .kind = ExpressionKind::construct, .type = type, .operands = components, .location = std::move(location)};
    node.immediate[0] = count;
    return append_node(std::move(node));
}

ExprId FunctionBuilder::extract(ExprId vector, std::uint32_t component, runes::Type type, SourceLocation location) {
    if (location.file.empty() && vector < _function->nodes.size()) {
        location = _function->node(vector).location;
    }
    return append_node(Expression{.kind = ExpressionKind::extract,
                                  .type = type,
                                  .operands = {vector, invalid_expr, invalid_expr, invalid_expr},
                                  .index = component,
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::field(ExprId value, std::size_t member, SourceLocation location) {
    const auto type = _function->node(value).type;
    if (!type.is_aggregate() || member >= type.aggregate->member_count())
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "structure or array field index is out of bounds",
                                 .location = std::move(location)}};
    return append_node(Expression{.kind = ExpressionKind::aggregate_extract,
                                  .type = runes::type_from_layout(type.aggregate->member_type(member)),
                                  .operands = {value, invalid_expr, invalid_expr, invalid_expr},
                                  .index = static_cast<std::uint32_t>(member),
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::insert_field(ExprId value, std::size_t member, ExprId field, SourceLocation location) {
    return append_node(Expression{.kind = ExpressionKind::aggregate_insert,
                                  .type = _function->node(value).type,
                                  .operands = {value, field, invalid_expr, invalid_expr},
                                  .index = static_cast<std::uint32_t>(member),
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::builtin(ExpressionKind kind, std::uint32_t component, SourceLocation location) {
    return append_node(Expression{
        .kind = kind, .type = runes::type_of<std::uint32_t>(), .index = component, .location = std::move(location)});
}

ExprId FunctionBuilder::stage_input(std::uint32_t location, runes::Type type, SourceLocation source_location) {
    return append_node(Expression{
        .kind = ExpressionKind::stage_input, .type = type, .index = location, .location = std::move(source_location)});
}

ExprId FunctionBuilder::buffer_size(std::uint32_t parameter, SourceLocation location) {
    return append_node(Expression{.kind = ExpressionKind::buffer_size,
                                  .type = runes::type_of<std::uint32_t>(),
                                  .index = parameter,
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::buffer_read(std::uint32_t parameter, ExprId index, runes::Type type, SourceLocation location,
                                    std::uint32_t byte_offset) {
    const auto root = function().parameters.at(parameter).element_type;
    const auto component = runes::storage_component(root, type, byte_offset).value_or(0);
    return append_node(Expression{.kind = ExpressionKind::buffer_read,
                                  .type = type,
                                  .operands = {index, invalid_expr, invalid_expr, invalid_expr},
                                  .immediate = {byte_offset, static_cast<std::uint32_t>(component),
                                                std::uint32_t(root.is_aggregate() && !type.is_aggregate()), 0},
                                  .index = parameter,
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::uniform_read(std::uint32_t parameter, runes::Type type, SourceLocation location,
                                     std::uint32_t byte_offset) {
    const auto root = function().parameters.at(parameter).element_type;
    const auto component = runes::storage_component(root, type, byte_offset).value_or(0);
    return append_node(Expression{.kind = ExpressionKind::uniform_read,
                                  .type = type,
                                  .immediate = {byte_offset, static_cast<std::uint32_t>(component),
                                                std::uint32_t(root.is_aggregate() && !type.is_aggregate()), 0},
                                  .index = parameter,
                                  .location = std::move(location)});
}

void FunctionBuilder::buffer_write(std::uint32_t parameter, ExprId index, ExprId value, SourceLocation location,
                                   std::uint32_t byte_offset) {
    append_statement(Statement{
        .kind = StatementKind::buffer_write,
        .operands = {index, value, invalid_expr, invalid_expr},
        .index = parameter,
        .byte_offset = byte_offset,
        .location = std::move(location),
    });
}

ExprId FunctionBuilder::atomic_fetch_add(std::uint32_t parameter, ExprId index, ExprId value, runes::Type type,
                                         SourceLocation location) {
    const auto id = append_node(Expression{.kind = ExpressionKind::atomic_fetch_add,
                                           .type = type,
                                           .operands = {index, value, invalid_expr, invalid_expr},
                                           .index = parameter,
                                           .location = location});
    append_statement(Statement{
        .kind = StatementKind::expression,
        .operands = {id, invalid_expr, invalid_expr, invalid_expr},
        .location = std::move(location),
    });
    return id;
}

ExprId FunctionBuilder::texture_size(std::uint32_t parameter, std::uint32_t component, SourceLocation location) {
    Expression node{.kind = ExpressionKind::texture_size,
                    .type = runes::type_of<std::uint32_t>(),
                    .index = parameter,
                    .location = std::move(location)};
    node.immediate[0] = component;
    return append_node(std::move(node));
}

ExprId FunctionBuilder::texture_read(std::uint32_t parameter, ExprId coordinate, runes::Type type,
                                     SourceLocation location) {
    return append_node(Expression{.kind = ExpressionKind::texture_read,
                                  .type = type,
                                  .operands = {coordinate, invalid_expr, invalid_expr, invalid_expr},
                                  .index = parameter,
                                  .location = std::move(location)});
}

ExprId FunctionBuilder::texture_sample_level(std::uint32_t texture_parameter, std::uint32_t sampler_parameter,
                                             ExprId uv, ExprId lod, runes::Type type, SourceLocation location,
                                             ExprId texture_index) {
    Expression node{.kind = ExpressionKind::texture_sample_level,
                    .type = type,
                    .operands = {uv, lod, texture_index, invalid_expr},
                    .index = texture_parameter,
                    .location = std::move(location)};
    node.immediate[0] = sampler_parameter;
    return append_node(std::move(node));
}

void FunctionBuilder::texture_write(std::uint32_t parameter, ExprId coordinate, ExprId value, SourceLocation location) {
    append_statement(Statement{
        .kind = StatementKind::texture_write,
        .operands = {coordinate, value, invalid_expr, invalid_expr},
        .index = parameter,
        .location = std::move(location),
    });
}

std::uint32_t FunctionBuilder::add_private(runes::Type type, std::uint32_t count, std::string name) {
    const auto index = static_cast<std::uint32_t>(_function->private_allocations.size());
    _function->private_allocations.emplace_back(runes::SharedAllocation{
        .element_type = type,
        .count = count,
        .name = std::move(name),
    });
    return index;
}

ExprId FunctionBuilder::private_read(std::uint32_t allocation, ExprId index, runes::Type type, SourceLocation location,
                                     std::uint32_t byte_offset) {
    const auto root = function().private_allocations.at(allocation).element_type;
    const auto component = runes::storage_component(root, type, byte_offset).value_or(0);
    return append_node(Expression{.kind = ExpressionKind::private_read,
                                  .type = type,
                                  .operands = {index, invalid_expr, invalid_expr, invalid_expr},
                                  .immediate = {byte_offset, static_cast<std::uint32_t>(component),
                                                std::uint32_t(root.is_aggregate() && !type.is_aggregate()), 0},
                                  .index = allocation,
                                  .location = std::move(location)});
}

void FunctionBuilder::private_write(std::uint32_t allocation, ExprId index, ExprId value, SourceLocation location,
                                    std::uint32_t byte_offset) {
    append_statement(Statement{
        .kind = StatementKind::private_write,
        .operands = {index, value, invalid_expr, invalid_expr},
        .index = allocation,
        .byte_offset = byte_offset,
        .location = std::move(location),
    });
}

void FunctionBuilder::set_position(ExprId value, SourceLocation location) {
    append_statement(Statement{
        .kind = StatementKind::set_position,
        .operands = {value, invalid_expr, invalid_expr, invalid_expr},
        .location = std::move(location),
    });
}

void FunctionBuilder::set_varying(std::uint32_t location, ExprId value, SourceLocation source_location) {
    append_statement(Statement{
        .kind = StatementKind::set_varying,
        .operands = {value, invalid_expr, invalid_expr, invalid_expr},
        .index = location,
        .location = std::move(source_location),
    });
}

void FunctionBuilder::set_color(std::uint32_t attachment, ExprId value, SourceLocation source_location) {
    append_statement(Statement{
        .kind = StatementKind::set_color,
        .operands = {value, invalid_expr, invalid_expr, invalid_expr},
        .index = attachment,
        .location = std::move(source_location),
    });
}

std::uint32_t FunctionBuilder::add_shared(runes::Type type, std::uint32_t count, std::string name) {
    const auto index = static_cast<std::uint32_t>(_function->shared_allocations.size());
    _function->shared_allocations.emplace_back(runes::SharedAllocation{
        .element_type = type,
        .count = count,
        .name = std::move(name),
    });
    return index;
}

ExprId FunctionBuilder::shared_read(std::uint32_t allocation, ExprId index, runes::Type type, SourceLocation location) {
    return append_node(Expression{.kind = ExpressionKind::shared_read,
                                  .type = type,
                                  .operands = {index, invalid_expr, invalid_expr, invalid_expr},
                                  .index = allocation,
                                  .location = std::move(location)});
}

void FunctionBuilder::shared_write(std::uint32_t allocation, ExprId index, ExprId value, SourceLocation location) {
    append_statement(Statement{
        .kind = StatementKind::shared_write,
        .operands = {index, value, invalid_expr, invalid_expr},
        .index = allocation,
        .location = std::move(location),
    });
}

void FunctionBuilder::assign(ExprId local, ExprId value, SourceLocation location) {
    if (local < _function->nodes.size() && _function->node(local).immutable)
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "cannot assign an immutable definition",
                                 .location = location}};
    append_statement(Statement{
        .kind = StatementKind::assign_local,
        .operands = {local, value, invalid_expr, invalid_expr},
        .location = std::move(location),
    });
}

void FunctionBuilder::barrier(SourceLocation location) {
    append_statement(Statement{.kind = StatementKind::barrier, .location = std::move(location)});
}
void FunctionBuilder::break_(SourceLocation location) {
    append_statement(Statement{.kind = StatementKind::break_, .location = std::move(location)});
}
void FunctionBuilder::continue_(SourceLocation location) {
    append_statement(Statement{.kind = StatementKind::continue_, .location = std::move(location)});
}
void FunctionBuilder::return_(std::optional<ExprId> value, SourceLocation location) {
    std::vector<ExprId> values;
    if (value) {
        values.push_back(*value);
    }
    return_values(std::move(values), std::move(location));
}

} // namespace runes::ast
