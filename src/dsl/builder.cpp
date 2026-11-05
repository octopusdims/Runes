#include <runes/dsl.hpp>
#include <utility>

namespace runes::dsl::detail {
namespace {
thread_local RecordingContext *active_builder = nullptr;
}

std::vector<ast::NodeId> RecordingContext::call(const Recording &callee, std::vector<ast::CallArgument> arguments,
                                                SourceLocation location) {
    if (!callee.function || !callee.function->callable || !callee.bindings ||
        callee.bindings->captures.size() != callee.function->captures.size())
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "call target has an invalid recording or capture table",
                                 .location = location}};
    std::vector<std::uint32_t> captures;
    captures.reserve(callee.function->captures.size());
    // Import in first-use order, preserving the entry signature while leaving
    // resource ownership outside the AST. Runtime verifies every instance.
    for (std::size_t i = 0; i < callee.function->captures.size(); ++i) {
        const auto &slot = callee.function->captures[i];
        captures.push_back(capture_resource(slot.descriptor.kind, slot.descriptor.element_type, slot.descriptor.access,
                                            callee.bindings->captures[i], location));
    }
    auto results = ast::FunctionBuilder::call(callee.function, std::move(arguments), std::move(captures), location);
    _bindings->calls.push_back(callee.bindings);
    return results;
}

std::uint32_t RecordingContext::capture_resource(ParameterKind kind, Type type, ResourceAccess access,
                                                 ResourceLease lease, SourceLocation location) {
    if (!lease)
        throw BuildFailure{Error{.code = ErrorCode::invalid_binding,
                                 .message = "cannot capture an empty runtime resource",
                                 .location = std::move(location)}};
    for (std::size_t i = 0; i < _bindings->captures.size(); ++i) {
        const auto &bound = _bindings->captures[i];
        auto &slot = function().captures[i];
        if (bound.owner() != lease.owner() || slot.descriptor.kind != kind || slot.descriptor.element_type != type)
            continue;
        if (bound.device_id() != lease.device_id())
            throw BuildFailure{Error{.code = ErrorCode::invalid_binding,
                                     .message = "captured resource has inconsistent device identity",
                                     .location = std::move(location)}};
        if (slot.descriptor.access != access) slot.descriptor.access = ResourceAccess::read_write;
        function().parameters[slot.parameter_index].access = slot.descriptor.access;
        return slot.parameter_index;
    }
    const auto index = add_capture({.name = "capture" + std::to_string(_bindings->captures.size()),
                                    .kind = kind,
                                    .element_type = type,
                                    .access = access});
    _bindings->captures.push_back(std::move(lease));
    return index;
}

RecordingContext &RecordingContext::current() {
    if (active_builder == nullptr) {
        throw BuildFailure{
            Error{.code = ErrorCode::invalid_program, .message = "DSL expression was used outside kernel recording"}};
    }
    return *active_builder;
}

RecordingContext *RecordingContext::try_current() noexcept { return active_builder; }
void RecordingContext::set_current(RecordingContext *builder) noexcept { active_builder = builder; }

BuilderScope::BuilderScope(RecordingContext &builder) noexcept : _previous{RecordingContext::try_current()} {
    RecordingContext::set_current(&builder);
}
BuilderScope::~BuilderScope() { RecordingContext::set_current(_previous); }

} // namespace runes::dsl::detail

namespace runes::dsl {

namespace {

BuiltinUInt3 builtin3(ast::NodeKind kind, const std::source_location &where) {
    auto &builder = detail::RecordingContext::current();
    const auto location = SourceLocation::current(where);
    return BuiltinUInt3{
        .x = detail::adopt_value<std::uint32_t>(builder, builder.builtin(kind, 0, location)),
        .y = detail::adopt_value<std::uint32_t>(builder, builder.builtin(kind, 1, location)),
        .z = detail::adopt_value<std::uint32_t>(builder, builder.builtin(kind, 2, location)),
    };
}

} // namespace

BuiltinUInt3 dispatch_id(const std::source_location &where) { return builtin3(ast::NodeKind::dispatch_id, where); }
BuiltinUInt3 dispatch_size(const std::source_location &where) { return builtin3(ast::NodeKind::dispatch_size, where); }
BuiltinUInt3 thread_id(const std::source_location &where) { return builtin3(ast::NodeKind::thread_id, where); }
BuiltinUInt3 threadgroup_id(const std::source_location &where) {
    return builtin3(ast::NodeKind::threadgroup_id, where);
}
BuiltinUInt3 threadgroup_size(const std::source_location &where) {
    return builtin3(ast::NodeKind::threadgroup_size, where);
}

} // namespace runes::dsl
