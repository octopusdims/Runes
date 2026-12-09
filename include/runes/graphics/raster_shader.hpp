#pragma once

#include <chrono>
#include <concepts>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

#include <runes/graphics/resource.hpp>
#include <runes/graphics/stage_io.hpp>
#include <runes/runtime/entry.hpp>
#include <runes/runtime/capture_binding.hpp>
#include <runes/ir/passes/pipeline.hpp>

namespace runes::graphics {

template<typename Inputs, typename Outputs, typename Resources, typename Definition>
class VertexShader {
private:
    std::optional<RecordedEntry> _entry;
    dsl::Function _recording;
    std::vector<CaptureBinding> _captures;
    std::optional<Error> _error;
    PreparationDiagnostics _preparation_diagnostics;

public:
    using input_contract = Inputs;
    using output_contract = Outputs;
    using resource_contract = Resources;
    using definition_type = Definition;

    explicit VertexShader(Definition definition) {
        static_assert(detail::has_position_v<Outputs>,
                      "vertex output contract must contain Position");
        try {
            const auto recording_start = std::chrono::steady_clock::now();
            dsl::detail::Recorder builder{EntryKind::vertex, 0, "runes_vertex_main"};
            _recording = builder.recording();
            dsl::detail::RecorderScope scope{builder};
            detail::ShaderResources<Resources> resources{builder};
            if constexpr (Resources::size == 0u &&
                          std::invocable<Definition &, VertexInput<Inputs>,
                                         VertexOutput<Outputs>>) {
                std::invoke(definition, VertexInput<Inputs>{builder},
                            VertexOutput<Outputs>{builder});
            } else {
                static_assert(std::invocable<Definition &, VertexInput<Inputs>,
                                             VertexOutput<Outputs>,
                                             detail::ShaderResources<Resources>>,
                              "vertex shader signature does not match its contracts");
                std::invoke(definition, VertexInput<Inputs>{builder},
                            VertexOutput<Outputs>{builder}, resources);
            }
            const double recording_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - recording_start).count();
            const auto validation_start = std::chrono::steady_clock::now();
            if (auto valid = builder.finish(); !valid) {
                _error = valid.error();
                return;
            }
            _recording = builder.recording();
            _recording.diagnostics.recording_ms = recording_ms;
            _recording.diagnostics.validation_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - validation_start).count();
            _preparation_diagnostics.recording_ms = recording_ms;
            auto prepared = RecordedEntry::create(_recording);
            if (!prepared) {
                _error = prepared.error();
            } else {
                _entry = *prepared;
                _captures = prepared->captures();
                _preparation_diagnostics = prepared->preparation_diagnostics();
                _preparation_diagnostics.recording_ms = recording_ms;
                _preparation_diagnostics.record_validation_ms += _recording.diagnostics.validation_ms;
            }
        } catch (const dsl::detail::BuildFailure &failure) {
            _error = failure.error();
        } catch (const ast::BuildFailure &failure) {
            _error = failure.error();
        } catch (const std::exception &exception) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"vertex shader recording failed: "} +
                                      exception.what()};
        }
    }

    [[nodiscard]] const RecordedEntry &entry() const { return *_entry; }
    [[nodiscard]] const PreparationDiagnostics &preparation_diagnostics() const noexcept { return _entry ? _entry->preparation_diagnostics() : _preparation_diagnostics; }
    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] std::shared_ptr<const ir::Function> ir_ptr() const { return _entry->ir_ptr(); }
    [[nodiscard]] const ir::Function &ir_function() const { return *ir_ptr(); }
    [[nodiscard]] std::string dump_ir() const { return ir::dump(ir_function()); }
    [[nodiscard]] std::string dump_ast() const { return ast::dump(*_recording.ast); }
    [[nodiscard]] const ast::Function &ast_function() const noexcept { return *_recording.ast; }
    [[nodiscard]] std::shared_ptr<const ast::Function> ast_ptr() const noexcept { return _recording.ast; }
    [[nodiscard]] const dsl::Function &recording() const noexcept { return _recording; }
    [[nodiscard]] const std::vector<CaptureBinding> &captures() const noexcept { return _captures; }
};

template<typename Inputs, typename Outputs, typename Resources = EmptyResources,
         typename Definition>
[[nodiscard]] auto make_vertex_shader(Definition definition) {
    return VertexShader<Inputs, Outputs, Resources, std::decay_t<Definition>>{
        std::move(definition)};
}

template<typename Inputs, typename Outputs, typename Resources, typename Definition>
class FragmentShader {
private:
    std::optional<RecordedEntry> _entry;
    dsl::Function _recording;
    std::vector<CaptureBinding> _captures;
    std::optional<Error> _error;
    PreparationDiagnostics _preparation_diagnostics;

public:
    using input_contract = Inputs;
    using output_contract = Outputs;
    using resource_contract = Resources;
    using definition_type = Definition;

    explicit FragmentShader(Definition definition) {
        static_assert(detail::has_color0_v<Outputs>,
                      "v0.1 fragment output must contain Color<0, float4>");
        try {
            const auto recording_start = std::chrono::steady_clock::now();
            dsl::detail::Recorder builder{EntryKind::fragment, 0, "runes_fragment_main"};
            _recording = builder.recording();
            dsl::detail::RecorderScope scope{builder};
            detail::ShaderResources<Resources> resources{builder};
            if constexpr (Resources::size == 0u &&
                          std::invocable<Definition &, FragmentInput<Inputs>,
                                         FragmentOutput<Outputs>>) {
                std::invoke(definition, FragmentInput<Inputs>{builder},
                            FragmentOutput<Outputs>{builder});
            } else {
                static_assert(std::invocable<Definition &, FragmentInput<Inputs>,
                                             FragmentOutput<Outputs>,
                                             detail::ShaderResources<Resources>>,
                              "fragment shader signature does not match its contracts");
                std::invoke(definition, FragmentInput<Inputs>{builder},
                            FragmentOutput<Outputs>{builder}, resources);
            }
            const double recording_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - recording_start).count();
            const auto validation_start = std::chrono::steady_clock::now();
            if (auto valid = builder.finish(); !valid) {
                _error = valid.error();
                return;
            }
            _recording = builder.recording();
            _recording.diagnostics.recording_ms = recording_ms;
            _recording.diagnostics.validation_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - validation_start).count();
            _preparation_diagnostics.recording_ms = recording_ms;
            auto prepared = RecordedEntry::create(_recording);
            if (!prepared) {
                _error = prepared.error();
            } else {
                _entry = *prepared;
                _captures = prepared->captures();
                _preparation_diagnostics = prepared->preparation_diagnostics();
                _preparation_diagnostics.recording_ms = recording_ms;
                _preparation_diagnostics.record_validation_ms += _recording.diagnostics.validation_ms;
            }
        } catch (const dsl::detail::BuildFailure &failure) {
            _error = failure.error();
        } catch (const ast::BuildFailure &failure) {
            _error = failure.error();
        } catch (const std::exception &exception) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"fragment shader recording failed: "} +
                                      exception.what()};
        }
    }

    [[nodiscard]] const RecordedEntry &entry() const { return *_entry; }
    [[nodiscard]] const PreparationDiagnostics &preparation_diagnostics() const noexcept { return _entry ? _entry->preparation_diagnostics() : _preparation_diagnostics; }
    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] std::shared_ptr<const ir::Function> ir_ptr() const { return _entry->ir_ptr(); }
    [[nodiscard]] const ir::Function &ir_function() const { return *ir_ptr(); }
    [[nodiscard]] std::string dump_ir() const { return ir::dump(ir_function()); }
    [[nodiscard]] std::string dump_ast() const { return ast::dump(*_recording.ast); }
    [[nodiscard]] const ast::Function &ast_function() const noexcept { return *_recording.ast; }
    [[nodiscard]] std::shared_ptr<const ast::Function> ast_ptr() const noexcept { return _recording.ast; }
    [[nodiscard]] const dsl::Function &recording() const noexcept { return _recording; }
    [[nodiscard]] const std::vector<CaptureBinding> &captures() const noexcept { return _captures; }
};

template<typename Inputs, typename Outputs, typename Resources = EmptyResources,
         typename Definition>
[[nodiscard]] auto make_fragment_shader(Definition definition) {
    return FragmentShader<Inputs, Outputs, Resources, std::decay_t<Definition>>{
        std::move(definition)};
}

} // namespace runes::graphics
