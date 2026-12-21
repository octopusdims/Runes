#include <runes/runtime/kernel.hpp>
#include "compiler.hpp"
#include <runes/runtime/capture.hpp>
#include "ir/translators/ast2ir.hpp"
#include <chrono>
#include <unordered_set>
#include <numeric>

namespace runes {
namespace {
struct Instance {
    const ast::Function *function;
    const dsl::FunctionBindings *bindings;
    bool operator==(const Instance &) const = default;
};
struct InstanceHash {
    std::size_t operator()(Instance instance) const noexcept {
        return std::hash<const void *>{}(instance.function) ^ (std::hash<const void *>{}(instance.bindings) << 1);
    }
};
struct CaptureCollector {
    std::vector<CaptureBinding> captures;
    std::unordered_set<Instance, InstanceHash> seen;
    ir::EntryLayout layout;
    [[noreturn]] static void fail(std::string message) {
        throw ast::BuildFailure{Error{.code = ErrorCode::invalid_binding, .message = std::move(message)}};
    }
    ResourceLease bound(const ast::Function &function, const dsl::FunctionBindings *bindings, std::size_t slot) {
        if (!bindings || bindings->captures.size() != function.captures.size())
            fail("capture binding table has the wrong size");
        return bindings->captures.at(slot);
    }
    std::uint32_t append(const ast::CaptureSlot &slot, const ResourceLease &lease) {
        auto resource = std::dynamic_pointer_cast<rhi::ResourceState>(lease.owner());
        if (!resource || !resource->owner || !lease.device_id() || resource->device_id != lease.device_id())
            fail("capture lease does not identify a live Runtime resource");
        for (auto &capture : captures) {
            if (capture.resource != resource || capture.descriptor.kind != slot.descriptor.kind ||
                capture.descriptor.texture_count != slot.descriptor.texture_count ||
                capture.descriptor.element_type != slot.descriptor.element_type)
                continue;
            if (capture.device_id != lease.device_id()) fail("captured resource has inconsistent device identity");
            if (capture.descriptor.access != slot.descriptor.access)
                capture.descriptor.access = ResourceAccess::read_write;
            layout.parameters[capture.parameter_index].access = capture.descriptor.access;
            return capture.parameter_index;
        }
        const auto parameter = static_cast<std::uint32_t>(layout.parameters.size());
        auto descriptor = slot.descriptor;
        descriptor.name = "capture" + std::to_string(captures.size());
        layout.parameters.push_back(descriptor);
        captures.push_back({std::move(resource), std::move(descriptor), lease.device_id(), parameter});
        return parameter;
    }
    void visit(const ast::Function &function, const dsl::FunctionBindings *bindings, bool root = false) {
        if (!seen.insert({&function, bindings}).second) return;
        if (bindings &&
            (bindings->captures.size() != function.captures.size() || bindings->calls.size() != function.calls.size()))
            fail("recording bindings do not match the function instance");
        for (std::size_t i = 0; i < function.captures.size(); ++i) {
            const auto &slot = function.captures[i];
            const auto parameter = append(slot, bound(function, bindings, i));
            if (root) layout.parameter_indices.at(slot.parameter_index) = parameter;
        }
        const auto block = [&](auto &&self, ast::BlockId id) -> void {
            for (const auto &statement : function.block(id).statements) {
                if (statement.kind == ast::StatementKind::return_values) break;
                if (statement.kind == ast::StatementKind::call) {
                    const auto &call = function.calls.at(statement.index);
                    const auto *child = bindings ? bindings->calls.at(statement.index).get() : nullptr;
                    for (std::size_t i = 0; i < call.callee->captures.size(); ++i) {
                        const auto parameter = call.capture_parameters.at(i);
                        const auto parent =
                            std::find_if(function.captures.begin(), function.captures.end(),
                                         [&](const auto &slot) { return slot.parameter_index == parameter; });
                        if (parent == function.captures.end()) fail("bound callee capture has no parent capture slot");
                        const auto a = bound(function, bindings, parent - function.captures.begin());
                        const auto b = bound(*call.callee, child, i);
                        if (a.owner() != b.owner() || a.device_id() != b.device_id())
                            fail("callee capture binding disagrees with its parent slot");
                    }
                    visit(*call.callee, child);
                }
                if (statement.body != ast::invalid_block) self(self, statement.body);
                if (statement.else_body != ast::invalid_block) self(self, statement.else_body);
            }
        };
        block(block, function.entry_block);
    }
};
} // namespace

std::expected<detail::ResolvedBindings, Error> detail::resolve_bindings(const dsl::Function &recording) {
    if (!recording.ast || recording.ast->callable)
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "recorded kernel is not an entry"});
    const auto validation_begin = std::chrono::steady_clock::now();
    if (auto valid = ast::validate(*recording.ast); !valid) return std::unexpected(valid.error());
    const auto validation_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - validation_begin).count();
    try {
        const auto &source = *recording.ast;
        // No resource graph to traverse. The compiler supplies the identity
        // layout in this case, including for direct RHI users.
        if (source.captures.empty() && source.calls.empty() &&
            (!recording.bindings || (recording.bindings->captures.empty() && recording.bindings->calls.empty())))
            return ResolvedBindings{.validation_ms = validation_ms};
        CaptureCollector collector;
        collector.layout.parameter_indices.resize(source.parameters.size(), ~0u);
        std::vector<bool> captured(source.parameters.size());
        for (const auto &slot : source.captures) captured[slot.parameter_index] = true;
        for (std::size_t i = 0; i < source.parameters.size(); ++i)
            if (!captured[i]) {
                collector.layout.parameter_indices[i] = static_cast<std::uint32_t>(collector.layout.parameters.size());
                collector.layout.parameters.push_back(source.parameters[i]);
            }
        collector.visit(source, recording.bindings.get(), true);
        return ResolvedBindings{std::move(collector.layout), std::move(collector.captures), validation_ms};
    } catch (const ast::BuildFailure &error) {
        return std::unexpected(error.error());
    } catch (const std::exception &error) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = error.what()});
    }
}
std::expected<RecordedEntry, Error> RecordedEntry::create(dsl::Function recording) {
    auto bindings = detail::resolve_bindings(recording);
    if (!bindings) return std::unexpected(bindings.error());
    auto description = compiler::describe_entry(recording.ast, bindings->layout ? &*bindings->layout : nullptr);
    if (!description) return std::unexpected(description.error());
    description->diagnostics.record_validation_ms += bindings->validation_ms + recording.diagnostics.validation_ms;
    RecordedEntry kernel;
    kernel._explicit_count = recording.ast->parameters.size() - recording.ast->captures.size();
    kernel._signature = std::move(description->signature);
    kernel._layout = std::move(description->layout);
    kernel._diagnostics.merge(std::move(description->diagnostics));
    kernel._diagnostics.recording_ms = recording.diagnostics.recording_ms;
    kernel._captures = std::move(bindings->captures);
    kernel._recording = std::move(recording);
    return kernel;
}
std::expected<RecordedEntry, Error> RecordedEntry::create(ir::Function function) {
    RecordedEntry kernel;
    kernel._explicit_count = function.parameters.size();
    kernel._function = std::make_shared<const ir::Function>(std::move(function));
    auto description = compiler::describe_entry(kernel._function);
    if (!description) return std::unexpected(description.error());
    kernel._signature = std::move(description->signature);
    kernel._layout = std::move(description->layout);
    return kernel;
}
std::shared_ptr<const ir::Function> RecordedEntry::ir_ptr() const {
    if (!_recording.ast) return _function;
    std::call_once(_expansion->once, [&] {
        auto lowered = compiler::prepare_entry({source(), &_layout, {.enabled = false}});
        if (!lowered) throw ast::BuildFailure{lowered.error()};
        _expansion->function = std::move(lowered->function);
        if (lowered->translation) _expansion->diagnostics.merge(std::move(*lowered->translation));
        _expansion->diagnostics.recording_ms = _diagnostics.recording_ms;
        _expansion->diagnostics.record_validation_ms += _diagnostics.record_validation_ms;
        _expansion->ready.store(true, std::memory_order_release);
    });
    return _expansion->function;
}
std::expected<Kernel, Error> Kernel::create(dsl::Function recording) {
    auto entry = RecordedEntry::create(std::move(recording));
    if (!entry) return std::unexpected(entry.error());
    if (entry->signature().entry != EntryKind::compute)
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "Kernel requires a compute entry"});
    return Kernel{std::move(*entry)};
}
std::expected<Kernel, Error> Kernel::create(ir::Function function) {
    auto entry = RecordedEntry::create(std::move(function));
    if (!entry) return std::unexpected(entry.error());
    if (entry->signature().entry != EntryKind::compute)
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "Kernel requires a compute entry"});
    return Kernel{std::move(*entry)};
}
} // namespace runes
