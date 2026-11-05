#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <runes/error.hpp>
#include <runes/ast/statement.hpp>
#include <runes/ast/tile.hpp>

namespace runes::ast {

// An optional native lowering of a Tile IR dot. The statement's body retains
// scalar FP32 accumulation for interpreters and unsupported device features.
// Scalar/vector IR types and their storage contracts remain unchanged.
struct TileDot {
    std::uint32_t shared_a{}, shared_b{}, private_output{};
    std::uint32_t m{}, n{}, k{}, group_size{};
    bool fp16_inputs{};
};

enum class PassingMode : std::uint8_t { value, reference, resource };
enum class DerivativeOrigin : std::uint8_t { none, jvp, vjp, grad };
struct FormalParameter {
    PassingMode mode{PassingMode::value};
    Type type;
    ExprId node{invalid_expr};
    std::uint32_t resource_parameter{};
};
struct CallArgument {
    PassingMode mode{PassingMode::value};
    ExprId node{invalid_expr};
    std::uint32_t resource_parameter{};
};
struct CaptureSlot {
    Parameter descriptor;
    std::uint32_t parameter_index{};
};
struct Function;
// Payloads are addressed directly by call/return statements. They carry no
// block/statement anchors and cannot turn an ordinary expression into a call.
struct Call {
    std::shared_ptr<const Function> callee;
    std::vector<CallArgument> arguments;
    std::vector<ExprId> results;
    std::vector<std::uint32_t> capture_parameters;
    SourceLocation location;
};
struct Return {
    std::vector<ExprId> values;
    SourceLocation location;
};

struct Function {
    std::string name{"kernel_main"};
    EntryKind entry{EntryKind::compute};
    std::uint8_t dimensions{1};
    std::vector<Parameter> parameters;
    std::vector<Expression> nodes;
    std::vector<Block> blocks;
    std::vector<SharedAllocation> private_allocations;
    std::vector<SharedAllocation> shared_allocations;
    BlockId entry_block{0};
    std::vector<TileDot> tile_dots;
    tile::Function tiles;
    bool callable{};
    std::vector<FormalParameter> formals;
    std::vector<Type> return_types;
    std::vector<CaptureSlot> captures;
    std::vector<Call> calls;
    std::vector<Return> returns;
    DerivativeOrigin derivative_origin{DerivativeOrigin::none};

    [[nodiscard]] const Expression &node(ExprId id) const;
    [[nodiscard]] Expression &node(ExprId id);
    [[nodiscard]] const Block &block(BlockId id) const;
    [[nodiscard]] Block &block(BlockId id);
};

[[nodiscard]] std::expected<void, Error> validate(const Function &function);
[[nodiscard]] std::string dump(const Function &function);
[[nodiscard]] std::uint64_t stable_hash(const Function &function);

} // namespace runes::ast
