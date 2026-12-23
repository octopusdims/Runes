#pragma once
#include <runes/ast/function.hpp>
#include <runes/ir/translators/diagnostics.hpp>

namespace runes::ir {

// Symbolic entry parameters selected by Runtime or an offline caller.
// parameter_indices maps each source parameter to the executable signature;
// capture_indices maps each source capture slot to that same signature.
struct EntryLayout {
    std::vector<Parameter> parameters;
    std::vector<std::uint32_t> parameter_indices;
    std::vector<std::uint32_t> capture_indices;
};
// Offline tools can explore the broad sharing heuristic. Runtime profiles
// admit narrower families measured on their target.
enum class AutoCallProfile : std::uint8_t { offline, inline_only, scalar_arithmetic };
struct ASTToIROptions {
    bool specialize_calls{false};
    const EntryLayout *layout{};
    std::span<const ImmutableBufferFacts> immutable_buffers{};
    CallPolicy call_policy{CallPolicy::Inline};
    bool device_functions{true};
    bool auto_preserve{true};
    AutoCallProfile auto_profile{AutoCallProfile::offline};
};
struct ASTToIRResult {
    std::shared_ptr<const Function> function;
    EntryLayout layout;
    TranslationDiagnostics diagnostics;
};

// Description validates the AST and returns a signature without executable
// blocks. Lowering expands the graph into statement-time executable IR.
[[nodiscard]] std::expected<ASTToIRResult, Error> describe_entry(const std::shared_ptr<const ast::Function> &source,
                                                                 const EntryLayout *layout = nullptr);
[[nodiscard]] std::expected<ASTToIRResult, Error> lower_entry(const std::shared_ptr<const ast::Function> &source,
                                                              ASTToIROptions options = {});

} // namespace runes::ir
