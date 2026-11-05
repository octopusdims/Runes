#pragma once
#include <runes/ast/function.hpp>
#include <runes/ir/pipeline.hpp>

namespace runes::ir {

// Symbolic entry parameters selected by Runtime or an offline caller.
// parameter_indices maps each source parameter to the executable signature;
// capture_indices maps each source capture slot to that same signature.
struct EntryLayout {
    std::vector<Parameter> parameters;
    std::vector<std::uint32_t> parameter_indices;
    std::vector<std::uint32_t> capture_indices;
};
struct ASTLoweringOptions {
    bool specialize_calls{false};
    const EntryLayout *layout{};
    std::span<const ImmutableBufferFacts> immutable_buffers{};
};
struct TranslatedEntry {
    std::shared_ptr<const Function> function;
    EntryLayout layout;
    PreparationDiagnostics diagnostics;
};

// Description validates the AST and returns a signature without executable
// blocks. Lowering expands the graph into statement-time executable IR.
[[nodiscard]] std::expected<TranslatedEntry, Error> describe_entry(const std::shared_ptr<const ast::Function> &source,
                                                                   const EntryLayout *layout = nullptr);
[[nodiscard]] std::expected<TranslatedEntry, Error> lower_entry(const std::shared_ptr<const ast::Function> &source,
                                                                ASTLoweringOptions options = {});

} // namespace runes::ir
