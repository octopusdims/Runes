#pragma once
#include <runes/dsl/detail/function_builder.hpp>
#include <functional>

namespace runes::tile {
using ValueId = std::uint32_t;
using Shape = std::vector<std::uint32_t>;
enum class Op : std::uint8_t { splat, arange, unary, binary, intrinsic, reshape, transpose,
    load, store, sum, max, dot, local, assign, cast, select };
// Tile values are separate from scalar/vector IR types. A blocked layout gives
// lane L elements L+s*group_size; reshapes/collectives redistribute through shared
// memory. The ordinary IR's one-to-four-lane type contract remains unchanged.
struct Node {
    Op op{};
    Shape shape;
    ir::Type element_type;
    std::vector<ValueId> operands;
    std::string detail;
    SourceLocation location;
    ValueId result{~0u};
    std::uint32_t parameter{~0u};
    ir::NodeId scalar{ir::invalid_node};
    bool fp16_storage{};
    ir::BlockId block{};
};
struct Function {
    std::vector<Node> nodes;
    std::uint32_t group_size{};
    [[nodiscard]] std::string dump() const;
};
struct NativeMatmul {
    std::uint32_t a{}, b{}, output{}, m{}, n{}, k{};
    bool relu{};
};
// Proves a complete, row-major FP16 dot (optionally followed by ReLU). Other
// dataflow, masks, layouts and control flow retain the general blocked lowering.
[[nodiscard]] std::optional<NativeMatmul> recognize_native_matmul(const Function &, const ir::Function &);
struct Storage {
    std::uint32_t registers{};
    std::uint32_t shared{~0u};
    bool fp16_exact{};
};
struct Value {
    ValueId id{};
    Shape shape;
    ir::Type type;
    // Reshape is a view: register contents and storage facts belong to the
    // allocation, rather than to the shape through which it is read.
    std::shared_ptr<Storage> storage;
};

// Incremental lowering allows language frontends to embed tiles in structured
// scalar control flow. Every inserted barrier is checked by entry finalization.
class Lowering {
    dsl::detail::FunctionBuilder &_builder;
    Function _ir;
    std::vector<Value> _values;
    std::uint32_t _group;
    SourceLocation _location;
    [[nodiscard]] ir::NodeId u32(std::uint32_t);
    [[nodiscard]] ir::NodeId index(std::uint32_t slot);
    [[nodiscard]] Value allocate(Op, Shape, ir::Type, std::vector<ValueId>, std::string = {});
    void compute(const Value &, const std::function<ir::NodeId(ir::NodeId, std::uint32_t)> &);
    void share(ValueId);
    [[nodiscard]] ir::NodeId read(ValueId, ir::NodeId, std::uint32_t, const Shape &);
    [[nodiscard]] ir::NodeId mapped_index(ir::NodeId, const Shape &, const Shape &);
public:
    Lowering(dsl::detail::FunctionBuilder &builder, std::uint32_t group) : _builder{builder}, _group{group} { _ir.group_size = group; }
    void location(SourceLocation location) { _location = std::move(location); }
    [[nodiscard]] const Function &ir_function() const { return _ir; }
    [[nodiscard]] const Value &value(ValueId id) const { return _values.at(id); }
    [[nodiscard]] ValueId splat(ir::NodeId, Shape);
    [[nodiscard]] ValueId arange(std::uint32_t begin, std::uint32_t end);
    [[nodiscard]] ValueId unary(ir::UnaryOp, ValueId);
    [[nodiscard]] ValueId binary(ir::BinaryOp, ValueId, ValueId);
    [[nodiscard]] ValueId intrinsic(ir::IntrinsicOp, ValueId);
    [[nodiscard]] ValueId cast(ValueId, ir::Type);
    [[nodiscard]] ValueId select(ValueId condition, ValueId yes, ValueId no);
    [[nodiscard]] ValueId reshape(ValueId, Shape);
    [[nodiscard]] ValueId transpose(ValueId);
    [[nodiscard]] ValueId reduce(ValueId, unsigned axis, bool maximum);
    [[nodiscard]] ValueId dot(ValueId, ValueId);
    [[nodiscard]] ValueId local(ValueId);
    void assign(ValueId destination, ValueId source);
    [[nodiscard]] ValueId load(ValueId offsets, ValueId mask, ir::NodeId other, ir::Type type,
        const std::function<ir::NodeId(ir::NodeId)> &read, std::uint32_t parameter = ~0u, bool fp16_storage = false);
    void store(ValueId offsets, ValueId values, ValueId mask,
        const std::function<void(ir::NodeId, ir::NodeId)> &write, std::uint32_t parameter = ~0u);
};
}
