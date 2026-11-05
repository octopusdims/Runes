#include <runes/runtime/recorded_kernel.hpp>
#include <runes/runtime/detail/capture.hpp>
#include <unordered_set>
#include <numeric>

namespace runes {
namespace {
struct Instance {
    const ast::Function *function;
    const dsl::CaptureBindings *bindings;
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
    ResourceLease bound(const ast::Function &function, const dsl::CaptureBindings *bindings, std::size_t slot) {
        if (!bindings || bindings->captures.size() != function.captures.size())
            fail("capture binding table has the wrong size");
        return bindings->captures.at(slot);
    }
    std::uint32_t append(const ast::CaptureSlot &slot, const ResourceLease &lease) {
        auto resource = std::dynamic_pointer_cast<detail::ResourceState>(lease.owner());
        if (!resource || !resource->owner || !lease.device_id() || resource->device_id != lease.device_id())
            fail("capture lease does not identify a live Runtime resource");
        for (auto &capture : captures) {
            if (capture.resource != resource || capture.descriptor.kind != slot.descriptor.kind ||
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
    void visit(const ast::Function &function, const dsl::CaptureBindings *bindings, bool root = false) {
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

std::expected<RecordedKernel, Error> RecordedKernel::create(dsl::Recording recording) {
    if (!recording.function || recording.function->callable)
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "recorded kernel is not an entry"});
    if (auto valid = ast::validate(*recording.function); !valid) return std::unexpected(valid.error());
    try {
        RecordedKernel kernel;
        const auto &source = *recording.function;
        kernel._explicit_count = source.parameters.size() - source.captures.size();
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
        auto description = ir::describe_entry(recording.function, &collector.layout);
        if (!description) return std::unexpected(description.error());
        kernel._function = std::move(description->function);
        kernel._layout = std::move(description->layout);
        kernel._diagnostics = std::move(description->diagnostics);
        kernel._diagnostics.recording_ms = recording.diagnostics.recording_ms;
        kernel._captures = std::move(collector.captures);
        kernel._recording = std::move(recording);
        return kernel;
    } catch (const ast::BuildFailure &error) {
        return std::unexpected(error.error());
    } catch (const std::exception &error) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = error.what()});
    }
}
std::expected<RecordedKernel, Error> RecordedKernel::create(ir::Function function) {
    if (auto valid = ir::validate(function); !valid) return std::unexpected(valid.error());
    RecordedKernel kernel;
    kernel._explicit_count = function.parameters.size();
    kernel._function = std::make_shared<const ir::Function>(std::move(function));
    return kernel;
}
std::shared_ptr<const ir::Function> RecordedKernel::ir_ptr() const {
    if (!_recording.function) return _function;
    std::call_once(_expansion->once, [&] {
        auto lowered = ir::lower_entry(_recording.function, {.layout = &_layout});
        if (!lowered) throw ast::BuildFailure{lowered.error()};
        _expansion->function = std::move(lowered->function);
        _expansion->diagnostics = std::move(lowered->diagnostics);
        _expansion->diagnostics.recording_ms = _diagnostics.recording_ms;
        _expansion->ready.store(true, std::memory_order_release);
    });
    return _expansion->function;
}
} // namespace runes
