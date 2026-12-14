#include <runes/dsl.hpp>
#include "ast/function_publication.hpp"
#include <atomic>
#include <utility>

namespace runes::dsl::detail {
namespace {
thread_local Recorder *active_builder = nullptr;
std::atomic<std::uint64_t> recorder_sequence{1};
}

std::uint64_t Recorder::next_id() noexcept {
    return recorder_sequence.fetch_add(1u, std::memory_order_relaxed);
}

Recorder::Recorder(EntryKind entry, std::uint8_t dimensions, std::string name)
    : ast::FunctionBuilder{std::make_shared<ast::Function>()}, _owned{true} {
    auto &source = ast::FunctionBuilder::function();
    source.name = std::move(name);
    source.entry = entry;
    source.dimensions = dimensions;
}

void Recorder::set_block_size(ThreadgroupSize size, SourceLocation location) {
    auto &source = ast::FunctionBuilder::function();
    if (_finished || source.callable || source.entry != EntryKind::compute || current_block() != source.entry_block)
        throw BuildFailure{Error{.code = ErrorCode::invalid_control_flow,
                                 .message = "set_block_size requires the top level of a compute kernel",
                                 .location = location}};
    if (source.block_size && !_inferred_tile_block_size)
        throw BuildFailure{Error{.code = ErrorCode::invalid_control_flow,
                                 .message = "set_block_size can only be called once per kernel",
                                 .location = location}};
    if (!valid_block_size(size, source.dimensions))
        throw BuildFailure{Error{.code = ErrorCode::invalid_binding,
                                 .message = "block size must be positive and match the kernel dimensionality",
                                 .location = location}};
    source.block_size = size;
    _inferred_tile_block_size = false;
}

std::expected<void, Error> Recorder::finish() {
    if (_finished) return {};
    if (!_owned) {
        if (auto valid = ast::validate(function()); !valid) return valid;
        _finished = Function{function_ptr(), _bindings, std::move(_diagnostics)};
        return {};
    }
    auto published = ast::detail::FunctionPublication::finish(ast::FunctionBuilder::function());
    if (!published) return std::unexpected(published.error());
    _finished = Function{std::move(*published), std::make_shared<const FunctionBindings>(std::move(*_bindings)),
                             std::move(_diagnostics)};
    return {};
}

std::vector<ast::ExprId> Recorder::call(const Function &callee, std::vector<ast::CallArgument> arguments,
                                        SourceLocation location, std::optional<CallPolicy> policy) {
    if (!callee.ast || !callee.ast->callable || !callee.bindings ||
        callee.bindings->captures.size() != callee.ast->captures.size())
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "call target has an invalid recording or capture table",
                                 .location = location}};
    std::vector<std::uint32_t> captures;
    captures.reserve(callee.ast->captures.size());
    // Import in first-use order, preserving the entry signature while leaving
    // resource ownership outside the AST. Runtime verifies every instance.
    for (std::size_t i = 0; i < callee.ast->captures.size(); ++i) {
        const auto &slot = callee.ast->captures[i];
        captures.push_back(capture_resource(slot.descriptor.kind, slot.descriptor.element_type, slot.descriptor.access,
                                            callee.bindings->captures[i], location, slot.descriptor.texture_count));
    }
    auto results = ast::FunctionBuilder::call(callee.ast, std::move(arguments), std::move(captures), std::move(location), policy);
    _bindings->calls.push_back(callee.bindings);
    return results;
}

std::uint32_t Recorder::capture_resource(ParameterKind kind, Type type, ResourceAccess access, ResourceLease lease,
                                         SourceLocation location, std::uint32_t texture_count) {
    if (!lease)
        throw BuildFailure{Error{.code = ErrorCode::invalid_binding,
                                 .message = "cannot capture an empty runtime resource",
                                 .location = std::move(location)}};
    auto &source = ast::FunctionBuilder::function();
    for (std::size_t i = 0; i < _bindings->captures.size(); ++i) {
        const auto &bound = _bindings->captures[i];
        auto &slot = source.captures[i];
        if (bound.owner() != lease.owner() || slot.descriptor.kind != kind ||
            slot.descriptor.texture_count != texture_count || slot.descriptor.element_type != type)
            continue;
        if (bound.device_id() != lease.device_id())
            throw BuildFailure{Error{.code = ErrorCode::invalid_binding,
                                     .message = "captured resource has inconsistent device identity",
                                     .location = std::move(location)}};
        if (slot.descriptor.access != access) slot.descriptor.access = ResourceAccess::read_write;
        source.parameters[slot.parameter_index].access = slot.descriptor.access;
        return slot.parameter_index;
    }
    const auto index = add_capture({.name = "capture" + std::to_string(_bindings->captures.size()),
                                    .kind = kind,
                                    .element_type = type,
                                    .access = access, .texture_count = texture_count});
    _bindings->captures.push_back(std::move(lease));
    return index;
}

Recorder &Recorder::current() {
    if (active_builder == nullptr) {
        throw BuildFailure{
            Error{.code = ErrorCode::invalid_program, .message = "DSL expression was used outside kernel recording"}};
    }
    return *active_builder;
}

Recorder *Recorder::try_current() noexcept { return active_builder; }
void Recorder::set_current(Recorder *builder) noexcept { active_builder = builder; }

RecorderScope::RecorderScope(Recorder &builder) noexcept : _previous{Recorder::try_current()} {
    Recorder::set_current(&builder);
}
RecorderScope::~RecorderScope() { Recorder::set_current(_previous); }

} // namespace runes::dsl::detail

namespace runes::dsl {

namespace {

BuiltinUInt3 builtin3(ast::ExpressionKind kind, const std::source_location &where) {
    auto &builder = detail::Recorder::current();
    const auto location = SourceLocation::current(where);
    return BuiltinUInt3{
        .x = detail::adopt_value<std::uint32_t>(builder, builder.builtin(kind, 0, location)),
        .y = detail::adopt_value<std::uint32_t>(builder, builder.builtin(kind, 1, location)),
        .z = detail::adopt_value<std::uint32_t>(builder, builder.builtin(kind, 2, location)),
    };
}

} // namespace

BuiltinUInt3 dispatch_id(const std::source_location &where) {
    return builtin3(ast::ExpressionKind::dispatch_id, where);
}
BuiltinUInt3 dispatch_size(const std::source_location &where) {
    return builtin3(ast::ExpressionKind::dispatch_size, where);
}
BuiltinUInt3 thread_id(const std::source_location &where) { return builtin3(ast::ExpressionKind::thread_id, where); }
BuiltinUInt3 threadgroup_id(const std::source_location &where) {
    return builtin3(ast::ExpressionKind::threadgroup_id, where);
}
BuiltinUInt3 threadgroup_size(const std::source_location &where) {
    return builtin3(ast::ExpressionKind::threadgroup_size, where);
}

} // namespace runes::dsl
