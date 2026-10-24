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
#include <runes/ir/type.hpp>

namespace runes::ir {

using NodeId = std::uint32_t;
using BlockId = std::uint32_t;

inline constexpr NodeId invalid_node = ~NodeId{0};
inline constexpr BlockId invalid_block = ~BlockId{0};

enum class Access : std::uint8_t { read, write, read_write };
enum class ParameterKind : std::uint8_t { buffer, uniform, texture, sampler, acceleration_structure };

struct Parameter {
    std::string name;
    ParameterKind kind{ParameterKind::buffer};
    Type element_type{};
    Access access{Access::read};
};

enum class UnaryOp : std::uint8_t { negate, logical_not, bit_not };
enum class IntrinsicOp : std::uint8_t {
    sqrt,
    sin,
    cos,
    floor,
    atan2,
    acos,
    exp,
    isfinite,
    pow,
    exp2,
    log2,
    fma,
    ordered_min,
    ordered_max,
    abs
};
[[nodiscard]] constexpr unsigned intrinsic_arity(IntrinsicOp op) noexcept {
    if (op > IntrinsicOp::abs) return 0u;
    if (op == IntrinsicOp::fma) return 3u;
    return op == IntrinsicOp::atan2 || op == IntrinsicOp::pow || op == IntrinsicOp::ordered_min ||
                   op == IntrinsicOp::ordered_max
               ? 2u
               : 1u;
}
enum class BinaryOp : std::uint8_t {
    add,
    subtract,
    multiply,
    divide,
    modulo,
    equal,
    not_equal,
    less,
    less_equal,
    greater,
    greater_equal,
    bit_and,
    bit_or,
    bit_xor,
    logical_and,
    logical_or,
    shift_left,
    shift_right,
};

enum class NodeKind : std::uint8_t {
    constant,
    local,
    unary,
    binary,
    cast,
    construct,
    extract,
    dispatch_id,
    dispatch_size,
    thread_id,
    threadgroup_id,
    threadgroup_size,
    stage_input,
    vertex_id,
    instance_id,
    buffer_size,
    buffer_read,
    uniform_read,
    texture_size,
    texture_read,
    texture_sample_level,
    private_read,
    shared_read,
    atomic_fetch_add,
    intrinsic,
    bitcast,
    trace_closest,
    trace_occluded,
    trace_result,
    subgroup_size,
    subgroup_lane_id,
    subgroup_sum,
    aggregate_extract,
    aggregate_insert,
};

enum class TraceResultKind : std::uint8_t { distance, instance_id, primitive_id, barycentric };

struct Node {
    NodeId id{invalid_node};
    NodeKind kind{NodeKind::constant};
    Type type{};
    std::array<NodeId, 4> operands{invalid_node, invalid_node, invalid_node, invalid_node};
    std::array<std::uint32_t, 4> immediate{};
    std::uint32_t index{0};
    UnaryOp unary{UnaryOp::negate};
    BinaryOp binary{BinaryOp::add};
    IntrinsicOp intrinsic{IntrinsicOp::sqrt};
    // A local definition is initialized once per execution of its declaration.
    // A declaration inside a loop executes again on every iteration.
    bool immutable{false};
    SourceLocation location{};
};

enum class StatementKind : std::uint8_t {
    declare_local,
    assign_local,
    buffer_write,
    texture_write,
    private_write,
    shared_write,
    set_position,
    set_varying,
    set_color,
    if_,
    for_,
    while_,
    loop,
    break_,
    continue_,
    return_,
    barrier,
    expression,
    tile_dot,
};

// for_ operands are {induction local, begin, end, step}. Begin initializes the
// local once; each test reads the current local/end and each increment reads
// the current local/step. Frontends snapshot bounds when value semantics apply.
struct Statement {
    StatementKind kind{StatementKind::expression};
    std::array<NodeId, 4> operands{invalid_node, invalid_node, invalid_node, invalid_node};
    BlockId body{invalid_block};
    BlockId else_body{invalid_block};
    std::uint32_t index{0};
    std::uint32_t byte_offset{0};
    SourceLocation location{};
};

struct Block {
    BlockId id{invalid_block};
    std::vector<Statement> statements;
};

struct SharedAllocation {
    Type element_type{};
    std::uint32_t count{0};
    std::string name;
};

enum class EntryKind : std::uint8_t { compute, vertex, fragment };

// An optional native lowering of a Tile IR dot. The statement's body retains
// scalar FP32 accumulation for interpreters and unsupported device features.
// Scalar/vector IR types and their storage contracts remain unchanged.
struct TileDot {
    std::uint32_t shared_a{}, shared_b{}, private_output{};
    std::uint32_t m{}, n{}, k{}, group_size{};
    bool fp16_inputs{};
};

struct Function {
    std::string name{"kernel_main"};
    EntryKind entry{EntryKind::compute};
    std::uint8_t dimensions{1};
    std::vector<Parameter> parameters;
    std::vector<Node> nodes;
    std::vector<Block> blocks;
    std::vector<SharedAllocation> private_allocations;
    std::vector<SharedAllocation> shared_allocations;
    BlockId entry_block{0};
    std::vector<TileDot> tile_dots;

    [[nodiscard]] const Node &node(NodeId id) const;
    [[nodiscard]] Node &node(NodeId id);
    [[nodiscard]] const Block &block(BlockId id) const;
    [[nodiscard]] Block &block(BlockId id);
};

[[nodiscard]] std::expected<void, Error> validate(const Function &function);
[[nodiscard]] std::string dump(const Function &function);
[[nodiscard]] std::uint64_t stable_hash(const Function &function);

} // namespace runes::ir
