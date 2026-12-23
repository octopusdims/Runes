#pragma once
#include <runes/ir/translators/ast2ir.hpp>
#include <runes/compiler/vertex_layout.hpp>
#include <variant>

namespace runes::compiler {
// Source and prepared artifacts own language data, never Runtime resources.
using EntrySource = std::variant<std::shared_ptr<const ast::Function>, std::shared_ptr<const ir::Function>>;
struct StageField {
    std::uint32_t location{};
    Type type{};
    SourceLocation source;
};
struct EntrySignature {
    EntryKind entry{EntryKind::compute};
    std::uint8_t dimensions{};
    std::vector<Parameter> parameters;
    std::vector<StageField> inputs, varyings;
    bool writes_position{}, writes_color{};
};
struct EntryDescription {
    EntrySignature signature;
    ir::EntryLayout layout;
    ir::TranslationDiagnostics diagnostics;
};
struct FeatureRequirements {
    bool full_threadgroups{};
    bool subgroup_size{}, subgroup_lane_id{}, subgroup_sum{};
    bool float_atomic_add{}, ray_tracing{};
};
struct PrepareRequest {
    EntrySource source;
    const ir::EntryLayout *layout{};
    ir::OptimizationOptions options;
    CallPolicy call_policy{CallPolicy::Inline};
    bool device_functions{true};
    bool auto_preserve{true};
    ir::AutoCallProfile auto_profile{ir::AutoCallProfile::offline};
};
struct PreparedEntry {
    std::shared_ptr<const ir::Function> function;
    // Owned semantic preconditions for this specialization, never resource handles.
    std::vector<ir::ImmutableBufferFacts> immutable_buffers;
    EntrySignature signature;
    FeatureRequirements requirements;
    std::optional<ir::TranslationDiagnostics> translation;
    ir::OptimizationDiagnostics diagnostics;
    std::uint64_t preparation_identity{};
};
[[nodiscard]] std::expected<EntryDescription, Error> describe_entry(const EntrySource &source,
                                                                  const ir::EntryLayout *layout = nullptr);
[[nodiscard]] std::expected<PreparedEntry, Error> prepare_entry(const PrepareRequest &request);
[[nodiscard]] std::expected<void, Error> validate_graphics_pipeline(const EntrySignature &vertex,
    const EntrySignature &fragment, const VertexLayout &layout);
[[nodiscard]] std::expected<void, Error> validate_graphics_pipeline(const ir::Function &vertex,
    const ir::Function &fragment, const VertexLayout &layout);
} // namespace runes::compiler
