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
#include <runes/ir/recorded_function.hpp>
#include <runes/ir/pipeline.hpp>

namespace runes::graphics {

template<typename Inputs, typename Outputs, typename Resources, typename Definition>
class VertexShader {
private:
    std::shared_ptr<const ir::Function> _function;
    std::shared_ptr<const ir::RecordedFunction> _recorded;
    std::vector<ir::CapturedResource> _captures;
    std::optional<Error> _error;
    ir::PreparationDiagnostics _preparation_diagnostics;

public:
    using input_contract = Inputs;
    using output_contract = Outputs;
    using resource_contract = Resources;
    using definition_type = Definition;

    explicit VertexShader(Definition definition) {
        auto function = std::make_shared<ir::Function>();
        _function = function;
        static_assert(detail::has_position_v<Outputs>,
                      "vertex output contract must contain Position");
        function->name = "runes_vertex_main";
        function->entry = runes::EntryKind::vertex;
        function->dimensions = 0u;
        function->blocks.push_back(ir::Block{.id = 0u});
        try {
            const auto recording_start = std::chrono::steady_clock::now();
            dsl::detail::FunctionBuilder builder{function};
            _recorded = builder.recorded_function();
            dsl::detail::BuilderScope scope{builder};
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
            _preparation_diagnostics.recording_ms = recording_ms;
            auto prepared = ir::finalize_entry(_recorded);
            if (!prepared) {
                _error = prepared.error();
            } else {
                _function = std::move(prepared->function);
                _captures = std::move(prepared->captures);
                _preparation_diagnostics = std::move(prepared->diagnostics);
                _preparation_diagnostics.recording_ms = recording_ms;
            }
        } catch (const dsl::detail::BuildFailure &failure) {
            _error = failure.error();
        } catch (const std::exception &exception) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"vertex shader recording failed: "} +
                                      exception.what()};
        }
    }

    [[nodiscard]] const ir::PreparationDiagnostics &preparation_diagnostics() const noexcept { return _preparation_diagnostics; }
    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] std::shared_ptr<const ir::Function> ir_ptr() const noexcept { return _function; }
    [[nodiscard]] const ir::Function &ir_function() const noexcept { return *_function; }
    [[nodiscard]] std::string dump_ir() const { return ir::dump(*_function); }
    [[nodiscard]] std::string dump_recorded_ir() const { return ir::dump_recorded(*_recorded); }
    [[nodiscard]] const ir::RecordedFunction &recorded_ir() const noexcept { return *_recorded; }
    [[nodiscard]] std::shared_ptr<const ir::RecordedFunction> recorded_ir_ptr() const noexcept {
        return _recorded;
    }
    [[nodiscard]] const std::vector<ir::CapturedResource> &captures() const noexcept {
        return _captures;
    }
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
    std::shared_ptr<const ir::Function> _function;
    std::shared_ptr<const ir::RecordedFunction> _recorded;
    std::vector<ir::CapturedResource> _captures;
    std::optional<Error> _error;
    ir::PreparationDiagnostics _preparation_diagnostics;

public:
    using input_contract = Inputs;
    using output_contract = Outputs;
    using resource_contract = Resources;
    using definition_type = Definition;

    explicit FragmentShader(Definition definition) {
        auto function = std::make_shared<ir::Function>();
        _function = function;
        static_assert(detail::has_color0_v<Outputs>,
                      "v0.1 fragment output must contain Color<0, float4>");
        function->name = "runes_fragment_main";
        function->entry = runes::EntryKind::fragment;
        function->dimensions = 0u;
        function->blocks.push_back(ir::Block{.id = 0u});
        try {
            const auto recording_start = std::chrono::steady_clock::now();
            dsl::detail::FunctionBuilder builder{function};
            _recorded = builder.recorded_function();
            dsl::detail::BuilderScope scope{builder};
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
            _preparation_diagnostics.recording_ms = recording_ms;
            auto prepared = ir::finalize_entry(_recorded);
            if (!prepared) {
                _error = prepared.error();
            } else {
                _function = std::move(prepared->function);
                _captures = std::move(prepared->captures);
                _preparation_diagnostics = std::move(prepared->diagnostics);
                _preparation_diagnostics.recording_ms = recording_ms;
            }
        } catch (const dsl::detail::BuildFailure &failure) {
            _error = failure.error();
        } catch (const std::exception &exception) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"fragment shader recording failed: "} +
                                      exception.what()};
        }
    }

    [[nodiscard]] const ir::PreparationDiagnostics &preparation_diagnostics() const noexcept { return _preparation_diagnostics; }
    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] std::shared_ptr<const ir::Function> ir_ptr() const noexcept { return _function; }
    [[nodiscard]] const ir::Function &ir_function() const noexcept { return *_function; }
    [[nodiscard]] std::string dump_ir() const { return ir::dump(*_function); }
    [[nodiscard]] std::string dump_recorded_ir() const { return ir::dump_recorded(*_recorded); }
    [[nodiscard]] const ir::RecordedFunction &recorded_ir() const noexcept { return *_recorded; }
    [[nodiscard]] std::shared_ptr<const ir::RecordedFunction> recorded_ir_ptr() const noexcept {
        return _recorded;
    }
    [[nodiscard]] const std::vector<ir::CapturedResource> &captures() const noexcept {
        return _captures;
    }
};

template<typename Inputs, typename Outputs, typename Resources = EmptyResources,
         typename Definition>
[[nodiscard]] auto make_fragment_shader(Definition definition) {
    return FragmentShader<Inputs, Outputs, Resources, std::decay_t<Definition>>{
        std::move(definition)};
}

} // namespace runes::graphics
