#pragma once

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

namespace runes::graphics {

template<typename Inputs, typename Outputs, typename Resources, typename Definition>
class VertexShader {
private:
    std::shared_ptr<ir::Function> _function;
    std::optional<Error> _error;

public:
    using input_contract = Inputs;
    using output_contract = Outputs;
    using resource_contract = Resources;
    using definition_type = Definition;

    explicit VertexShader(Definition definition)
        : _function{std::make_shared<ir::Function>()} {
        static_assert(std::is_trivially_copyable_v<Definition>,
                      "shader captures must be trivially copyable host constants or DSL Callable values; runtime resources must use ResourceContract");
        static_assert(detail::has_position_v<Outputs>,
                      "vertex output contract must contain Position");
        _function->name = "runes_vertex_main";
        _function->entry = ir::EntryKind::vertex;
        _function->dimensions = 0u;
        _function->blocks.push_back(ir::Block{.id = 0u});
        try {
            dsl::detail::FunctionBuilder builder{_function};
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
            if (auto result = ir::validate(*_function); !result) {
                _error = result.error();
            }
        } catch (const dsl::detail::BuildFailure &failure) {
            _error = failure.error();
        } catch (const std::exception &exception) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"vertex shader recording failed: "} +
                                      exception.what()};
        }
    }

    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] std::shared_ptr<const ir::Function> ir_ptr() const noexcept { return _function; }
    [[nodiscard]] const ir::Function &ir_function() const noexcept { return *_function; }
    [[nodiscard]] std::string dump_ir() const { return ir::dump(*_function); }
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
    std::shared_ptr<ir::Function> _function;
    std::optional<Error> _error;

public:
    using input_contract = Inputs;
    using output_contract = Outputs;
    using resource_contract = Resources;
    using definition_type = Definition;

    explicit FragmentShader(Definition definition)
        : _function{std::make_shared<ir::Function>()} {
        static_assert(std::is_trivially_copyable_v<Definition>,
                      "shader captures must be trivially copyable host constants or DSL Callable values; runtime resources must use ResourceContract");
        static_assert(detail::has_color0_v<Outputs>,
                      "v0.1 fragment output must contain Color<0, float4>");
        _function->name = "runes_fragment_main";
        _function->entry = ir::EntryKind::fragment;
        _function->dimensions = 0u;
        _function->blocks.push_back(ir::Block{.id = 0u});
        try {
            dsl::detail::FunctionBuilder builder{_function};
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
            if (auto result = ir::validate(*_function); !result) {
                _error = result.error();
            }
        } catch (const dsl::detail::BuildFailure &failure) {
            _error = failure.error();
        } catch (const std::exception &exception) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"fragment shader recording failed: "} +
                                      exception.what()};
        }
    }

    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] std::shared_ptr<const ir::Function> ir_ptr() const noexcept { return _function; }
    [[nodiscard]] const ir::Function &ir_function() const noexcept { return *_function; }
    [[nodiscard]] std::string dump_ir() const { return ir::dump(*_function); }
};

template<typename Inputs, typename Outputs, typename Resources = EmptyResources,
         typename Definition>
[[nodiscard]] auto make_fragment_shader(Definition definition) {
    return FragmentShader<Inputs, Outputs, Resources, std::decay_t<Definition>>{
        std::move(definition)};
}

} // namespace runes::graphics
