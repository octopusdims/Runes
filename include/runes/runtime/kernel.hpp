#pragma once
#include <mutex>
#include <atomic>
#include <runes/dsl/function.hpp>
#include <runes/ir/translators/ast2ir.hpp>
#include <runes/runtime/capture_binding.hpp>
#include <runes/runtime/diagnostics.hpp>

namespace runes {
// Runtime retains resources independently of the immutable AST. Direct IR
// frontends use the same validation and backend preparation path.
class Kernel {
    std::shared_ptr<const ir::Function> _function;
    dsl::Function _recording;
    ir::EntryLayout _layout;
    PreparationDiagnostics _diagnostics;
    std::vector<CaptureBinding> _captures;
    std::size_t _explicit_count{};
    struct Expansion {
        std::once_flag once;
        std::shared_ptr<const ir::Function> function;
        PreparationDiagnostics diagnostics;
        std::atomic<bool> ready{false};
    };
    std::shared_ptr<Expansion> _expansion = std::make_shared<Expansion>();
    Kernel() = default;

  public:
    [[nodiscard]] static std::expected<Kernel, Error> create(dsl::Function recording);
    [[nodiscard]] static std::expected<Kernel, Error> create(ir::Function function);
    [[nodiscard]] const ir::Function &ir_function() const { return *ir_ptr(); }
    [[nodiscard]] std::shared_ptr<const ir::Function> ir_ptr() const;
    [[nodiscard]] std::shared_ptr<const ir::Function> compilation_signature() const noexcept { return _function; }
    [[nodiscard]] const PreparationDiagnostics &preparation_diagnostics() const noexcept {
        return _expansion->ready.load(std::memory_order_acquire) ? _expansion->diagnostics : _diagnostics;
    }
    [[nodiscard]] const dsl::Function &recording() const noexcept { return _recording; }
    [[nodiscard]] const ir::EntryLayout &entry_layout() const noexcept { return _layout; }
    [[nodiscard]] const auto &captures() const noexcept { return _captures; }
    [[nodiscard]] std::size_t parameter_count() const noexcept { return _explicit_count; }
    [[nodiscard]] std::string dump_ir() const { return ir::dump(ir_function()); }
};
} // namespace runes
