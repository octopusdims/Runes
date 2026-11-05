#pragma once

#include <runes/autodiff/transform.hpp>

#include <variant>

namespace runes::ad::detail {
using ValueId = std::uint32_t;
using RegionId = std::uint32_t;
using OriginId = std::uint32_t;
inline constexpr auto invalid_value = ~ValueId{0};
inline constexpr auto invalid_region = ~RegionId{0};
inline constexpr auto invalid_origin = ~OriginId{0};
struct CallFrame {
    std::uint32_t parent{~std::uint32_t{0}};
    std::uint32_t source_function{};
    SourceLocation location;
};
struct Origin {
    SourceLocation location;
    ast::ExprId source_node{ast::invalid_expr};
    std::uint32_t source_function{};
    std::uint32_t call_path{~std::uint32_t{0}};
};
// first_lane indexes the corresponding flattened inputs or outputs vector.
struct LeafRange {
    runes::Type source_type;
    std::uint32_t first_lane{}, lane_count{};
};
struct ValueInfo {
    runes::ScalarKind scalar{runes::ScalarKind::void_};
    RegionId defining_region{invalid_region};
    OriginId origin{invalid_origin};
};
struct Evaluate {
    ValueId result{invalid_value};
    ast::ExpressionKind kind{ast::ExpressionKind::constant};
    std::array<ValueId, 4> operands{invalid_value, invalid_value, invalid_value, invalid_value};
    std::array<std::uint32_t, 4> immediate{};
    runes::UnaryOp unary{runes::UnaryOp::negate};
    runes::BinaryOp binary{runes::BinaryOp::add};
    runes::IntrinsicOp intrinsic{runes::IntrinsicOp::sqrt};
};
struct Merge { ValueId result{invalid_value}, then_value{invalid_value}, else_value{invalid_value}; };
struct Conditional {
    ValueId predicate{invalid_value};
    RegionId then_region{invalid_region}, else_region{invalid_region};
    std::vector<Merge> merges;
    OriginId origin{invalid_origin};
};
using Instruction = std::variant<Evaluate, Conditional>;
struct Region { std::vector<Instruction> instructions; };
struct NormalizationStatistics {
    std::size_t source_functions{}, source_nodes{}, expanded_calls{}, unrolled_iterations{};
};
struct NormalizedFunction {
    std::vector<LeafRange> input_leaves, output_leaves;
    std::vector<ValueId> inputs, outputs;
    std::vector<ValueInfo> values;
    std::vector<Origin> origins;
    std::vector<CallFrame> call_frames;
    std::vector<Region> regions;
    RegionId entry{invalid_region};
    NormalizationStatistics statistics;
};
[[nodiscard]] std::expected<NormalizedFunction, Error>
normalize_pure_callable(const std::shared_ptr<const ast::Function> &, const TransformOptions &);
[[nodiscard]] std::expected<void, Error> validate_normalized(const NormalizedFunction &);
[[nodiscard]] std::expected<TransformResult, Error> differentiate_and_lower(const NormalizedFunction &,
                                                                            const TransformRequest &);
} // namespace runes::ad::detail
