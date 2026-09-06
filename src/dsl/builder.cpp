#include <runes/dsl.hpp>

#include <utility>

namespace runes::dsl::detail {

namespace {
thread_local FunctionBuilder *active_builder = nullptr;
}

FunctionBuilder::FunctionBuilder(std::shared_ptr<ir::Function> function)
    : _function{std::move(function)}, _block_stack{_function->entry_block} {}

ir::BlockId FunctionBuilder::current_block() const {
    if (_block_stack.empty()) {
        throw BuildFailure{Error{.code = ErrorCode::invalid_control_flow,
                                 .message = "no active IR block"}};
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
        throw BuildFailure{Error{.code = ErrorCode::invalid_control_flow,
                                 .message = "attempted to leave the kernel entry block"}};
    }
    _block_stack.pop_back();
}

ir::NodeId FunctionBuilder::literal(ir::Type type,
                                    std::array<std::uint32_t, 4> words,
                                    SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::constant,
                                .type = type,
                                .immediate = words,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::local(ir::Type type, std::optional<ir::NodeId> initial,
                                  SourceLocation location) {
    const auto id = append_node(ir::Node{.kind = ir::NodeKind::local,
                                         .type = type,
                                         .location = location});
    append_statement(ir::Statement{
        .kind = ir::StatementKind::declare_local,
        .operands = {id, initial.value_or(ir::invalid_node), ir::invalid_node, ir::invalid_node},
        .location = std::move(location),
    });
    return id;
}

ir::NodeId FunctionBuilder::unary(ir::UnaryOp op, ir::NodeId value, ir::Type type,
                                  SourceLocation location) {
    if (location.file.empty() && value < _function->nodes.size()) {
        location = _function->node(value).location;
    }
    return append_node(ir::Node{.kind = ir::NodeKind::unary,
                                .type = type,
                                .operands = {value, ir::invalid_node, ir::invalid_node,
                                             ir::invalid_node},
                                .unary = op,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::binary(ir::BinaryOp op, ir::NodeId lhs, ir::NodeId rhs,
                                   ir::Type type, SourceLocation location) {
    if (location.file.empty() && lhs < _function->nodes.size()) {
        location = _function->node(lhs).location;
    }
    if (location.file.empty() && rhs < _function->nodes.size()) {
        location = _function->node(rhs).location;
    }
    return append_node(ir::Node{.kind = ir::NodeKind::binary,
                                .type = type,
                                .operands = {lhs, rhs, ir::invalid_node,
                                             ir::invalid_node},
                                .binary = op,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::cast(ir::NodeId value, ir::Type type,
                                 SourceLocation location) {
    if (location.file.empty() && value < _function->nodes.size()) {
        location = _function->node(value).location;
    }
    return append_node(ir::Node{.kind = ir::NodeKind::cast,
                                .type = type,
                                .operands = {value, ir::invalid_node, ir::invalid_node,
                                             ir::invalid_node},
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::construct(ir::Type type,
                                      std::array<ir::NodeId, 4> components,
                                      std::uint32_t count,
                                      SourceLocation location) {
    if (location.file.empty()) {
        for (std::uint32_t i = 0u; i < count && i < components.size(); ++i) {
            if (components[i] < _function->nodes.size() &&
                !_function->node(components[i]).location.file.empty()) {
                location = _function->node(components[i]).location;
                break;
            }
        }
    }
    ir::Node node{.kind = ir::NodeKind::construct,
                  .type = type,
                  .operands = components,
                  .location = std::move(location)};
    node.immediate[0] = count;
    return append_node(std::move(node));
}

ir::NodeId FunctionBuilder::extract(ir::NodeId vector, std::uint32_t component,
                                    ir::Type type, SourceLocation location) {
    if (location.file.empty() && vector < _function->nodes.size()) {
        location = _function->node(vector).location;
    }
    return append_node(ir::Node{.kind = ir::NodeKind::extract,
                                .type = type,
                                .operands = {vector, ir::invalid_node, ir::invalid_node,
                                             ir::invalid_node},
                                .index = component,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::builtin(ir::NodeKind kind, std::uint32_t component,
                                    SourceLocation location) {
    return append_node(ir::Node{.kind = kind,
                                .type = ir::type_of<std::uint32_t>(),
                                .index = component,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::stage_input(std::uint32_t location, ir::Type type,
                                        SourceLocation source_location) {
    return append_node(ir::Node{.kind = ir::NodeKind::stage_input,
                                .type = type,
                                .index = location,
                                .location = std::move(source_location)});
}

ir::NodeId FunctionBuilder::buffer_size(std::uint32_t parameter,
                                        SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::buffer_size,
                                .type = ir::type_of<std::uint32_t>(),
                                .index = parameter,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::buffer_read(std::uint32_t parameter, ir::NodeId index,
                                        ir::Type type, SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::buffer_read,
                                .type = type,
                                .operands = {index, ir::invalid_node, ir::invalid_node,
                                             ir::invalid_node},
                                .index = parameter,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::uniform_read(std::uint32_t parameter, ir::Type type,
                                         SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::uniform_read,
                                .type = type,
                                .index = parameter,
                                .location = std::move(location)});
}

void FunctionBuilder::buffer_write(std::uint32_t parameter, ir::NodeId index,
                                   ir::NodeId value, SourceLocation location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::buffer_write,
        .operands = {index, value, ir::invalid_node, ir::invalid_node},
        .index = parameter,
        .location = std::move(location),
    });
}

ir::NodeId FunctionBuilder::atomic_fetch_add(std::uint32_t parameter,
                                             ir::NodeId index, ir::NodeId value,
                                             ir::Type type, SourceLocation location) {
    const auto id = append_node(ir::Node{.kind = ir::NodeKind::atomic_fetch_add,
                                         .type = type,
                                         .operands = {index, value, ir::invalid_node,
                                                      ir::invalid_node},
                                         .index = parameter,
                                         .location = location});
    append_statement(ir::Statement{
        .kind = ir::StatementKind::expression,
        .operands = {id, ir::invalid_node, ir::invalid_node, ir::invalid_node},
        .location = std::move(location),
    });
    return id;
}

ir::NodeId FunctionBuilder::texture_size(std::uint32_t parameter,
                                         std::uint32_t component,
                                         SourceLocation location) {
    ir::Node node{.kind = ir::NodeKind::texture_size,
                  .type = ir::type_of<std::uint32_t>(),
                  .index = parameter,
                  .location = std::move(location)};
    node.immediate[0] = component;
    return append_node(std::move(node));
}

ir::NodeId FunctionBuilder::texture_read(std::uint32_t parameter,
                                         ir::NodeId coordinate, ir::Type type,
                                         SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::texture_read,
                                .type = type,
                                .operands = {coordinate, ir::invalid_node,
                                             ir::invalid_node, ir::invalid_node},
                                .index = parameter,
                                .location = std::move(location)});
}

ir::NodeId FunctionBuilder::texture_sample_level(std::uint32_t texture_parameter,
                                                 std::uint32_t sampler_parameter,
                                                 ir::NodeId uv, ir::NodeId lod,
                                                 ir::Type type,
                                                 SourceLocation location) {
    ir::Node node{.kind = ir::NodeKind::texture_sample_level,
                  .type = type,
                  .operands = {uv, lod, ir::invalid_node, ir::invalid_node},
                  .index = texture_parameter,
                  .location = std::move(location)};
    node.immediate[0] = sampler_parameter;
    return append_node(std::move(node));
}

void FunctionBuilder::texture_write(std::uint32_t parameter,
                                    ir::NodeId coordinate, ir::NodeId value,
                                    SourceLocation location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::texture_write,
        .operands = {coordinate, value, ir::invalid_node, ir::invalid_node},
        .index = parameter,
        .location = std::move(location),
    });
}

std::uint32_t FunctionBuilder::add_private(ir::Type type, std::uint32_t count,
                                           std::string name) {
    const auto index = static_cast<std::uint32_t>(_function->private_allocations.size());
    _function->private_allocations.emplace_back(ir::SharedAllocation{
        .element_type = type,
        .count = count,
        .name = std::move(name),
    });
    return index;
}

ir::NodeId FunctionBuilder::private_read(std::uint32_t allocation,
                                         ir::NodeId index, ir::Type type,
                                         SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::private_read,
                                .type = type,
                                .operands = {index, ir::invalid_node, ir::invalid_node,
                                             ir::invalid_node},
                                .index = allocation,
                                .location = std::move(location)});
}

void FunctionBuilder::private_write(std::uint32_t allocation, ir::NodeId index,
                                    ir::NodeId value, SourceLocation location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::private_write,
        .operands = {index, value, ir::invalid_node, ir::invalid_node},
        .index = allocation,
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

void FunctionBuilder::set_varying(std::uint32_t location, ir::NodeId value,
                                  SourceLocation source_location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::set_varying,
        .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node},
        .index = location,
        .location = std::move(source_location),
    });
}

void FunctionBuilder::set_color(std::uint32_t attachment, ir::NodeId value,
                                SourceLocation source_location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::set_color,
        .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node},
        .index = attachment,
        .location = std::move(source_location),
    });
}

std::uint32_t FunctionBuilder::add_shared(ir::Type type, std::uint32_t count,
                                          std::string name) {
    const auto index = static_cast<std::uint32_t>(_function->shared_allocations.size());
    _function->shared_allocations.emplace_back(ir::SharedAllocation{
        .element_type = type,
        .count = count,
        .name = std::move(name),
    });
    return index;
}

ir::NodeId FunctionBuilder::shared_read(std::uint32_t allocation, ir::NodeId index,
                                        ir::Type type, SourceLocation location) {
    return append_node(ir::Node{.kind = ir::NodeKind::shared_read,
                                .type = type,
                                .operands = {index, ir::invalid_node, ir::invalid_node,
                                             ir::invalid_node},
                                .index = allocation,
                                .location = std::move(location)});
}

void FunctionBuilder::shared_write(std::uint32_t allocation, ir::NodeId index,
                                   ir::NodeId value, SourceLocation location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::shared_write,
        .operands = {index, value, ir::invalid_node, ir::invalid_node},
        .index = allocation,
        .location = std::move(location),
    });
}

void FunctionBuilder::assign(ir::NodeId local, ir::NodeId value,
                             SourceLocation location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::assign_local,
        .operands = {local, value, ir::invalid_node, ir::invalid_node},
        .location = std::move(location),
    });
}

void FunctionBuilder::barrier(SourceLocation location) {
    append_statement(ir::Statement{.kind = ir::StatementKind::barrier,
                                    .location = std::move(location)});
}
void FunctionBuilder::break_(SourceLocation location) {
    append_statement(ir::Statement{.kind = ir::StatementKind::break_,
                                    .location = std::move(location)});
}
void FunctionBuilder::continue_(SourceLocation location) {
    append_statement(ir::Statement{.kind = ir::StatementKind::continue_,
                                    .location = std::move(location)});
}
void FunctionBuilder::return_(std::optional<ir::NodeId> value, SourceLocation location) {
    append_statement(ir::Statement{
        .kind = ir::StatementKind::return_,
        .operands = {value.value_or(ir::invalid_node), ir::invalid_node, ir::invalid_node,
                     ir::invalid_node},
        .location = std::move(location),
    });
}

FunctionBuilder &FunctionBuilder::current() {
    if (active_builder == nullptr) {
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "DSL expression was used outside kernel recording"}};
    }
    return *active_builder;
}

FunctionBuilder *FunctionBuilder::try_current() noexcept { return active_builder; }
void FunctionBuilder::set_current(FunctionBuilder *builder) noexcept { active_builder = builder; }

BuilderScope::BuilderScope(FunctionBuilder &builder) noexcept
    : _previous{FunctionBuilder::try_current()} {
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
        .x = Expr<std::uint32_t>{builder, builder.builtin(kind, 0, location)},
        .y = Expr<std::uint32_t>{builder, builder.builtin(kind, 1, location)},
        .z = Expr<std::uint32_t>{builder, builder.builtin(kind, 2, location)},
    };
}

} // namespace

BuiltinUInt3 dispatch_id(const std::source_location &where) {
    return builtin3(ir::NodeKind::dispatch_id, where);
}
BuiltinUInt3 dispatch_size(const std::source_location &where) {
    return builtin3(ir::NodeKind::dispatch_size, where);
}
BuiltinUInt3 thread_id(const std::source_location &where) {
    return builtin3(ir::NodeKind::thread_id, where);
}
BuiltinUInt3 threadgroup_id(const std::source_location &where) {
    return builtin3(ir::NodeKind::threadgroup_id, where);
}
BuiltinUInt3 threadgroup_size(const std::source_location &where) {
    return builtin3(ir::NodeKind::threadgroup_size, where);
}

} // namespace runes::dsl
