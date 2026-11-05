#include <runes/dsl.hpp>

#include <utility>

namespace runes::dsl::detail {

namespace {
thread_local FunctionBuilder *active_builder = nullptr;
}

FunctionBuilder::FunctionBuilder(std::shared_ptr<ir::Function> function)
    : _function{std::move(function)}, _recorded{std::make_shared<ir::RecordedFunction>()},
      _block_stack{_function->entry_block} {
    _recorded->body = _function;
}

void FunctionBuilder::set_callable(std::vector<runes::Type> returns) {
    _recorded->callable = true;
    _recorded->return_types = std::move(returns);
}

ir::NodeId FunctionBuilder::add_value_parameter(runes::Type type, bool reference, SourceLocation location) {
    auto node = append_node(ir::Node{.kind = ir::NodeKind::local, .type = type, .location = std::move(location)});
    _function->node(node).immutable = !reference;
    _recorded->formals.push_back({reference ? ir::PassingMode::reference : ir::PassingMode::value, type, node, 0});
    return node;
}

void FunctionBuilder::add_resource_parameter(std::uint32_t parameter) {
    _recorded->formals.push_back(
        {ir::PassingMode::resource, _function->parameters.at(parameter).element_type, ir::invalid_node, parameter});
}

std::vector<ir::NodeId> FunctionBuilder::call(std::shared_ptr<const ir::RecordedFunction> callee,
                                              std::vector<ir::CallArgument> arguments, SourceLocation location) {
    if (!callee || !callee->callable) {
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "call target is not a recorded Callable",
                                 .location = location}};
    }
    // Register transitive captures at the call's recording position so entry
    // bindings retain first-use order even when a later statement captures directly.
    for (const auto &capture : callee->captures) {
        (void)capture_resource(capture.descriptor.kind, capture.descriptor.element_type, capture.descriptor.access,
                               capture.resource, capture.device_id, location);
    }
    std::vector<ir::NodeId> results;
    for (auto type : callee->return_types) {
        results.push_back(append_node(ir::Node{.kind = ir::NodeKind::local, .type = type, .location = location}));
    }
    _recorded->calls.push_back({current_block(), _function->block(current_block()).statements.size(), std::move(callee),
                                std::move(arguments), results, location});
    append_statement(ir::Statement{.kind = ir::StatementKind::expression, .location = std::move(location)});
    // Return slots are not exposed as DSL values. Define snapshots after the
    // call anchor, including when inlining lowers returns to assignments.
    for (auto &result : results) {
        result = definition(_function->node(result).type, result, _function->node(result).location);
    }
    return results;
}

void FunctionBuilder::return_values(std::vector<ir::NodeId> values, SourceLocation location) {
    if (!_recorded->callable) {
        append_statement(ir::Statement{.kind = ir::StatementKind::return_,
                                       .operands = {values.empty() ? ir::invalid_node : values.front(),
                                                    ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                       .location = std::move(location)});
        return;
    }
    _recorded->returns.push_back(
        {current_block(), _function->block(current_block()).statements.size(), std::move(values), location});
    append_statement(ir::Statement{.kind = ir::StatementKind::expression, .location = std::move(location)});
}

std::uint32_t FunctionBuilder::capture_resource(runes::ParameterKind kind, runes::Type type,
                                                runes::ResourceAccess access,
                                                std::shared_ptr<runes::detail::ResourceState> resource,
                                                std::uint64_t device_id, SourceLocation location) {
    if (!resource) {
        throw BuildFailure{Error{.code = ErrorCode::invalid_binding,
                                 .message = "cannot capture an empty runtime resource",
                                 .location = std::move(location)}};
    }
    for (auto &capture : _recorded->captures) {
        if (capture.resource != resource || capture.descriptor.kind != kind ||
            capture.descriptor.element_type != type) {
            continue;
        }
        if (capture.device_id != device_id) {
            throw BuildFailure{Error{.code = ErrorCode::invalid_binding,
                                     .message = "captured resource has inconsistent device identity",
                                     .location = std::move(location)}};
        }
        if (capture.descriptor.access != access) {
            capture.descriptor.access = runes::ResourceAccess::read_write;
        }
        _function->parameters[capture.parameter_index].access = capture.descriptor.access;
        return capture.parameter_index;
    }
    const auto index = static_cast<std::uint32_t>(_function->parameters.size());
    runes::Parameter descriptor{.name = "capture" + std::to_string(_recorded->captures.size()),
                                .kind = kind,
                                .element_type = type,
                                .access = access};
    _function->parameters.push_back(descriptor);
    _recorded->captures.push_back({std::move(resource), std::move(descriptor), device_id, index});
    return index;
}

ir::BlockId FunctionBuilder::current_block() const {
    if (_block_stack.empty()) {
        throw BuildFailure{Error{.code = ErrorCode::invalid_control_flow, .message = "no active IR block"}};
    }
    return _block_stack.back();
}

ir::NodeId FunctionBuilder::append_node(ir::Node node) {
    node.id = static_cast<ir::NodeId>(_function->nodes.size());
    _function->nodes.emplace_back(std::move(node));
    return _function->nodes.back().id;
}

void FunctionBuilder::append_statement(ir::Statement statement) {
    _function->block(current_block()).statements.emplace_back(std::move(statement));
}

ir::BlockId FunctionBuilder::create_block() {
    const auto id = static_cast<ir::BlockId>(_function->blocks.size());
    _function->blocks.emplace_back(ir::Block{.id = id});
    return id;
}

void FunctionBuilder::push_block(ir::BlockId block) { _block_stack.emplace_back(block); }

void FunctionBuilder::pop_block() {
    if (_block_stack.size() <= 1u) {
        throw BuildFailure{
            Error{.code = ErrorCode::invalid_control_flow, .message = "attempted to leave the kernel entry block"}};
    }
    _block_stack.pop_back();
}

ir::NodeId FunctionBuilder::literal(runes::Type type, std::array<std::uint32_t, 4> words, SourceLocation location) {
    return append_node(
        ir::Node{.kind = ir::NodeKind::constant, .type = type, .immediate = words, .location = std::move(location)});
}

ir::NodeId FunctionBuilder::local(runes::Type type, std::optional<ir::NodeId> initial, SourceLocation location) {
    const auto id = append_node(ir::Node{.kind = ir::NodeKind::local, .type = type, .location = location});
    append_statement(ir::Statement{
        .kind = ir::StatementKind::declare_local,
        .operands = {id, initial.value_or(ir::invalid_node), ir::invalid_node, ir::invalid_node},
        .location = std::move(location),
    });
    return id;
}

ir::NodeId FunctionBuilder::definition(runes::Type type, ir::NodeId initial, SourceLocation location) {
    if (initial == ir::invalid_node)
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "immutable definitions require an initializer",
                                 .location = location}};
    const auto id = local(type, initial, std::move(location));
    _function->node(id).immutable = true;
    return id;
}

ir::NodeId FunctionBuilder::unary(runes::UnaryOp op, ir::NodeId value, runes::Type type, SourceLocation location) {
    if (location.file.empty() && value < _function->nodes.size()) {
        location = _function->node(value).location;
    }
    return append_node(ir::Node{.kind = ir::NodeKind::unary,
                                .type = type,
                                .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                .unary = op,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::binary(runes::BinaryOp op, ir::NodeId lhs, ir::NodeId rhs, runes::Type type,
                                   SourceLocation location) {
    if (location.file.empty() && lhs < _function->nodes.size()) {
        location = _function->node(lhs).location;
    }
    if (location.file.empty() && rhs < _function->nodes.size()) {
        location = _function->node(rhs).location;
    }
    return append_node(ir::Node{.kind = ir::NodeKind::binary,
                                .type = type,
                                .operands = {lhs, rhs, ir::invalid_node, ir::invalid_node},
                                .binary = op,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::intrinsic(runes::IntrinsicOp op, std::array<ir::NodeId, 4> operands, runes::Type type,
                                      SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::intrinsic,
                                .type = type,
                                .operands = operands,
                                .intrinsic = op,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::trace(std::uint32_t parameter, ir::NodeId origin_tmin, ir::NodeId direction_tmax,
                                  ir::NodeId mask, bool closest, SourceLocation location) {
    const auto result =
        append_node(ir::Node{.kind = closest ? ir::NodeKind::trace_closest : ir::NodeKind::trace_occluded,
                             .type = runes::type_of<bool>(),
                             .operands = {origin_tmin, direction_tmax, mask, ir::invalid_node},
                             .index = parameter,
                             .location = location});
    append_statement(ir::Statement{.kind = ir::StatementKind::expression,
                                   .operands = {result, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                   .location = std::move(location)});
    return result;
}

ir::NodeId FunctionBuilder::trace_result(ir::NodeId trace, runes::TraceResultKind field, SourceLocation location) {
    const auto type = field == runes::TraceResultKind::distance      ? runes::type_of<float>()
                      : field == runes::TraceResultKind::barycentric ? runes::type_of<float2>()
                                                                     : runes::type_of<std::uint32_t>();
    return append_node(ir::Node{.kind = ir::NodeKind::trace_result,
                                .type = type,
                                .operands = {trace, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                .index = static_cast<std::uint32_t>(field),
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::bitcast(ir::NodeId value, runes::Type type, SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::bitcast,
                                .type = type,
                                .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::cast(ir::NodeId value, runes::Type type, SourceLocation location) {
    if (location.file.empty() && value < _function->nodes.size()) {
        location = _function->node(value).location;
    }
    return append_node(ir::Node{.kind = ir::NodeKind::cast,
                                .type = type,
                                .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::construct(runes::Type type, std::array<ir::NodeId, 4> components, std::uint32_t count,
                                      SourceLocation location) {
    if (location.file.empty()) {
        for (std::uint32_t i = 0u; i < count && i < components.size(); ++i) {
            if (components[i] < _function->nodes.size() && !_function->node(components[i]).location.file.empty()) {
                location = _function->node(components[i]).location;
                break;
            }
        }
    }
    ir::Node node{
        .kind = ir::NodeKind::construct, .type = type, .operands = components, .location = std::move(location)};
    node.immediate[0] = count;
    return append_node(std::move(node));
}

ir::NodeId FunctionBuilder::extract(ir::NodeId vector, std::uint32_t component, runes::Type type,
                                    SourceLocation location) {
    if (location.file.empty() && vector < _function->nodes.size()) {
        location = _function->node(vector).location;
    }
    return append_node(ir::Node{.kind = ir::NodeKind::extract,
                                .type = type,
                                .operands = {vector, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                .index = component,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::field(ir::NodeId value, std::size_t member, SourceLocation location) {
    const auto type = _function->node(value).type;
    if (!type.is_aggregate() || member >= type.aggregate->member_count())
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "structure or array field index is out of bounds",
                                 .location = std::move(location)}};
    return append_node(ir::Node{.kind = ir::NodeKind::aggregate_extract,
                                .type = runes::type_from_layout(type.aggregate->member_type(member)),
                                .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                .index = static_cast<std::uint32_t>(member),
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::insert_field(ir::NodeId value, std::size_t member, ir::NodeId field,
                                         SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::aggregate_insert,
                                .type = _function->node(value).type,
                                .operands = {value, field, ir::invalid_node, ir::invalid_node},
                                .index = static_cast<std::uint32_t>(member),
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::builtin(ir::NodeKind kind, std::uint32_t component, SourceLocation location) {
    return append_node(ir::Node{
        .kind = kind, .type = runes::type_of<std::uint32_t>(), .index = component, .location = std::move(location)});
}

ir::NodeId FunctionBuilder::stage_input(std::uint32_t location, runes::Type type, SourceLocation source_location) {
    return append_node(ir::Node{
        .kind = ir::NodeKind::stage_input, .type = type, .index = location, .location = std::move(source_location)});
}

ir::NodeId FunctionBuilder::buffer_size(std::uint32_t parameter, SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::buffer_size,
                                .type = runes::type_of<std::uint32_t>(),
                                .index = parameter,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::buffer_read(std::uint32_t parameter, ir::NodeId index, runes::Type type,
                                        SourceLocation location, std::uint32_t byte_offset) {
    const auto root = function().parameters.at(parameter).element_type;
    const auto component = runes::storage_component(root, type, byte_offset).value_or(0);
    return append_node(ir::Node{.kind = ir::NodeKind::buffer_read,
                                .type = type,
                                .operands = {index, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                .immediate = {byte_offset, static_cast<std::uint32_t>(component),
                                              std::uint32_t(root.is_aggregate() && !type.is_aggregate()), 0},
                                .index = parameter,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::uniform_read(std::uint32_t parameter, runes::Type type, SourceLocation location,
                                         std::uint32_t byte_offset) {
    const auto root = function().parameters.at(parameter).element_type;
    const auto component = runes::storage_component(root, type, byte_offset).value_or(0);
    return append_node(ir::Node{.kind = ir::NodeKind::uniform_read,
                                .type = type,
                                .immediate = {byte_offset, static_cast<std::uint32_t>(component),
                                              std::uint32_t(root.is_aggregate() && !type.is_aggregate()), 0},
                                .index = parameter,
                                .location = std::move(location)});
}

void FunctionBuilder::buffer_write(std::uint32_t parameter, ir::NodeId index, ir::NodeId value, SourceLocation location,
                                   std::uint32_t byte_offset) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::buffer_write,
        .operands = {index, value, ir::invalid_node, ir::invalid_node},
        .index = parameter,
        .byte_offset = byte_offset,
        .location = std::move(location),
    });
}

ir::NodeId FunctionBuilder::atomic_fetch_add(std::uint32_t parameter, ir::NodeId index, ir::NodeId value,
                                             runes::Type type, SourceLocation location) {
    const auto id = append_node(ir::Node{.kind = ir::NodeKind::atomic_fetch_add,
                                         .type = type,
                                         .operands = {index, value, ir::invalid_node, ir::invalid_node},
                                         .index = parameter,
                                         .location = location});
    append_statement(ir::Statement{
        .kind = ir::StatementKind::expression,
        .operands = {id, ir::invalid_node, ir::invalid_node, ir::invalid_node},
        .location = std::move(location),
    });
    return id;
}

ir::NodeId FunctionBuilder::texture_size(std::uint32_t parameter, std::uint32_t component, SourceLocation location) {
    ir::Node node{.kind = ir::NodeKind::texture_size,
                  .type = runes::type_of<std::uint32_t>(),
                  .index = parameter,
                  .location = std::move(location)};
    node.immediate[0] = component;
    return append_node(std::move(node));
}

ir::NodeId FunctionBuilder::texture_read(std::uint32_t parameter, ir::NodeId coordinate, runes::Type type,
                                         SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::texture_read,
                                .type = type,
                                .operands = {coordinate, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                .index = parameter,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::texture_sample_level(std::uint32_t texture_parameter, std::uint32_t sampler_parameter,
                                                 ir::NodeId uv, ir::NodeId lod, runes::Type type,
                                                 SourceLocation location) {
    ir::Node node{.kind = ir::NodeKind::texture_sample_level,
                  .type = type,
                  .operands = {uv, lod, ir::invalid_node, ir::invalid_node},
                  .index = texture_parameter,
                  .location = std::move(location)};
    node.immediate[0] = sampler_parameter;
    return append_node(std::move(node));
}

void FunctionBuilder::texture_write(std::uint32_t parameter, ir::NodeId coordinate, ir::NodeId value,
                                    SourceLocation location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::texture_write,
        .operands = {coordinate, value, ir::invalid_node, ir::invalid_node},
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

ir::NodeId FunctionBuilder::private_read(std::uint32_t allocation, ir::NodeId index, runes::Type type,
                                         SourceLocation location, std::uint32_t byte_offset) {
    const auto root = function().private_allocations.at(allocation).element_type;
    const auto component = runes::storage_component(root, type, byte_offset).value_or(0);
    return append_node(ir::Node{.kind = ir::NodeKind::private_read,
                                .type = type,
                                .operands = {index, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                .immediate = {byte_offset, static_cast<std::uint32_t>(component),
                                              std::uint32_t(root.is_aggregate() && !type.is_aggregate()), 0},
                                .index = allocation,
                                .location = std::move(location)});
}

void FunctionBuilder::private_write(std::uint32_t allocation, ir::NodeId index, ir::NodeId value,
                                    SourceLocation location, std::uint32_t byte_offset) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::private_write,
        .operands = {index, value, ir::invalid_node, ir::invalid_node},
        .index = allocation,
        .byte_offset = byte_offset,
        .location = std::move(location),
    });
}

void FunctionBuilder::set_position(ir::NodeId value, SourceLocation location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::set_position,
        .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node},
        .location = std::move(location),
    });
}

void FunctionBuilder::set_varying(std::uint32_t location, ir::NodeId value, SourceLocation source_location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::set_varying,
        .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node},
        .index = location,
        .location = std::move(source_location),
    });
}

void FunctionBuilder::set_color(std::uint32_t attachment, ir::NodeId value, SourceLocation source_location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::set_color,
        .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node},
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

ir::NodeId FunctionBuilder::shared_read(std::uint32_t allocation, ir::NodeId index, runes::Type type,
                                        SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::shared_read,
                                .type = type,
                                .operands = {index, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                .index = allocation,
                                .location = std::move(location)});
}

void FunctionBuilder::shared_write(std::uint32_t allocation, ir::NodeId index, ir::NodeId value,
                                   SourceLocation location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::shared_write,
        .operands = {index, value, ir::invalid_node, ir::invalid_node},
        .index = allocation,
        .location = std::move(location),
    });
}

void FunctionBuilder::assign(ir::NodeId local, ir::NodeId value, SourceLocation location) {
    if (local < _function->nodes.size() && _function->node(local).immutable)
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "cannot assign an immutable definition",
                                 .location = location}};
    append_statement(ir::Statement{
        .kind = ir::StatementKind::assign_local,
        .operands = {local, value, ir::invalid_node, ir::invalid_node},
        .location = std::move(location),
    });
}

void FunctionBuilder::barrier(SourceLocation location) {
    append_statement(ir::Statement{.kind = ir::StatementKind::barrier, .location = std::move(location)});
}
void FunctionBuilder::break_(SourceLocation location) {
    append_statement(ir::Statement{.kind = ir::StatementKind::break_, .location = std::move(location)});
}
void FunctionBuilder::continue_(SourceLocation location) {
    append_statement(ir::Statement{.kind = ir::StatementKind::continue_, .location = std::move(location)});
}
void FunctionBuilder::return_(std::optional<ir::NodeId> value, SourceLocation location) {
    std::vector<ir::NodeId> values;
    if (value) {
        values.push_back(*value);
    }
    return_values(std::move(values), std::move(location));
}

FunctionBuilder &FunctionBuilder::current() {
    if (active_builder == nullptr) {
        throw BuildFailure{
            Error{.code = ErrorCode::invalid_program, .message = "DSL expression was used outside kernel recording"}};
    }
    return *active_builder;
}

FunctionBuilder *FunctionBuilder::try_current() noexcept { return active_builder; }
void FunctionBuilder::set_current(FunctionBuilder *builder) noexcept { active_builder = builder; }

BuilderScope::BuilderScope(FunctionBuilder &builder) noexcept : _previous{FunctionBuilder::try_current()} {
    FunctionBuilder::set_current(&builder);
}
BuilderScope::~BuilderScope() { FunctionBuilder::set_current(_previous); }

} // namespace runes::dsl::detail

namespace runes::dsl {

namespace {

BuiltinUInt3 builtin3(ir::NodeKind kind, const std::source_location &where) {
    auto &builder = detail::FunctionBuilder::current();
    const auto location = SourceLocation::current(where);
    return BuiltinUInt3{
        .x = detail::adopt_value<std::uint32_t>(builder, builder.builtin(kind, 0, location)),
        .y = detail::adopt_value<std::uint32_t>(builder, builder.builtin(kind, 1, location)),
        .z = detail::adopt_value<std::uint32_t>(builder, builder.builtin(kind, 2, location)),
    };
}

} // namespace

BuiltinUInt3 dispatch_id(const std::source_location &where) { return builtin3(ir::NodeKind::dispatch_id, where); }
BuiltinUInt3 dispatch_size(const std::source_location &where) { return builtin3(ir::NodeKind::dispatch_size, where); }
BuiltinUInt3 thread_id(const std::source_location &where) { return builtin3(ir::NodeKind::thread_id, where); }
BuiltinUInt3 threadgroup_id(const std::source_location &where) { return builtin3(ir::NodeKind::threadgroup_id, where); }
BuiltinUInt3 threadgroup_size(const std::source_location &where) {
    return builtin3(ir::NodeKind::threadgroup_size, where);
}

} // namespace runes::dsl
