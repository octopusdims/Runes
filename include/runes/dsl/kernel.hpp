#pragma once
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <runes/dsl/resource_parameter.hpp>

namespace runes::dsl {
// Inclusive host recording cost only. Labels never enter the device program.
template <typename F>
    requires std::same_as<std::invoke_result_t<F>, void>
void record_region(std::string name, F &&record) {
    auto &builder = detail::Recorder::current();
    const auto before = builder.function().nodes.size();
    const auto start = std::chrono::steady_clock::now();
    std::invoke(std::forward<F>(record));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    builder.add_region({std::move(name), builder.function().nodes.size() - before,
                        std::chrono::duration<double, std::milli>(elapsed).count()});
}

inline void set_block_size(std::uint32_t x, std::uint32_t y = 1, std::uint32_t z = 1,
                           const std::source_location &where = std::source_location::current()) {
    detail::Recorder::current().set_block_size({x, y, z}, SourceLocation::current(where));
}

template <unsigned Dimensions, typename Definition> class KernelDefinition {
    Function _recording;
    std::optional<Error> _error;

  protected:
    template <typename Kernel>
    [[nodiscard]] static Kernel variant(Kernel kernel, ThreadgroupSize size) {
        if (!kernel._error) {
            if (!valid_block_size(size, Dimensions)) {
                kernel._error = Error{.code = ErrorCode::invalid_binding,
                                      .message = "block size must be positive and match the kernel dimensionality"};
            } else {
                auto ast = std::make_shared<runes::ast::Function>(*kernel._recording.ast);
                ast->block_size = size;
                kernel._recording.ast = std::move(ast);
            }
        }
        return kernel;
    }

  public:
    using definition_type = Definition;
    using traits = detail::function_traits<Definition>;
    using args_tuple = typename traits::args_tuple;
    static constexpr unsigned dimensions = Dimensions;
    explicit KernelDefinition(Definition definition) {
        try {
            static_assert(std::same_as<typename traits::return_type, void>, "Runes kernel lambdas must return void");
            const auto start = std::chrono::steady_clock::now();
            detail::Recorder builder{EntryKind::compute, static_cast<std::uint8_t>(Dimensions)};
            detail::RecorderScope scope{builder};
            _recording = builder.recording();
            detail::invoke_kernel<Definition, args_tuple>(definition, builder,
                                                          std::make_index_sequence<traits::arity>{});
            const auto validation = std::chrono::steady_clock::now();
            if (auto valid = builder.finish(); !valid) _error = valid.error();
            _recording = builder.recording();
            _recording.diagnostics.recording_ms = std::chrono::duration<double, std::milli>(validation - start).count();
            _recording.diagnostics.validation_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - validation).count();
        } catch (const detail::BuildFailure &e) {
            _error = e.error();
        } catch (const ast::BuildFailure &e) {
            _error = e.error();
        } catch (const std::exception &e) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"kernel recording failed: "} + e.what()};
        }
    }
    [[nodiscard]] ThreadgroupSize block_size() const noexcept {
        return _recording.ast ? _recording.ast->effective_block_size() : default_block_size(Dimensions);
    }
    [[nodiscard]] const Function &recording() const noexcept { return _recording; }
    [[nodiscard]] const ast::Function &ast_function() const { return *_recording.ast; }
    [[nodiscard]] std::shared_ptr<const ast::Function> ast_ptr() const noexcept { return _recording.ast; }
    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] std::string dump_ast() const { return ast::dump(ast_function()); }
};

template <typename Definition> class Kernel1D : public KernelDefinition<1, Definition> {
  public:
    [[nodiscard]] Kernel1D with_block_size(ThreadgroupSize size) const {
        return this->variant(*this, size);
    }
    explicit(false) Kernel1D(Definition definition) : KernelDefinition<1, Definition>{std::move(definition)} {}
};
template <typename Definition> Kernel1D(Definition) -> Kernel1D<std::decay_t<Definition>>;

template <typename Definition> class Kernel2D : public KernelDefinition<2, Definition> {
  public:
    [[nodiscard]] Kernel2D with_block_size(ThreadgroupSize size) const {
        return this->variant(*this, size);
    }
    explicit(false) Kernel2D(Definition definition) : KernelDefinition<2, Definition>{std::move(definition)} {}
};
template <typename Definition> Kernel2D(Definition) -> Kernel2D<std::decay_t<Definition>>;

template <typename Definition> class Kernel3D : public KernelDefinition<3, Definition> {
  public:
    [[nodiscard]] Kernel3D with_block_size(ThreadgroupSize size) const {
        return this->variant(*this, size);
    }
    explicit(false) Kernel3D(Definition definition) : KernelDefinition<3, Definition>{std::move(definition)} {}
};
template <typename Definition> Kernel3D(Definition) -> Kernel3D<std::decay_t<Definition>>;

} // namespace runes::dsl
