#pragma once

#include <runes/ast/function.hpp>
#include <exception>
#include <optional>
#include <utility>

namespace runes::ast {

class BuildFailure final : public std::exception {
  private:
    Error _error;
    std::string _description;

  public:
    explicit BuildFailure(Error error) : _error{std::move(error)}, _description{_error.describe()} {}

    [[nodiscard]] const char *what() const noexcept override { return _description.c_str(); }
    [[nodiscard]] const Error &error() const noexcept { return _error; }
};

class FunctionBuilder {
  private:
    std::shared_ptr<Function> _function;
    std::vector<BlockId> _block_stack;

  public:
    explicit FunctionBuilder(std::shared_ptr<Function> function);

    [[nodiscard]] Function &function() noexcept { return *_function; }
    [[nodiscard]] const Function &function() const noexcept { return *_function; }
    [[nodiscard]] std::shared_ptr<Function> function_ptr() const noexcept { return _function; }
    void set_callable(std::vector<runes::Type> returns);
    [[nodiscard]] NodeId add_value_parameter(runes::Type type, bool reference, SourceLocation location = {});
    void add_resource_parameter(std::uint32_t parameter);
    [[nodiscard]] std::vector<NodeId> call(std::shared_ptr<const Function> callee, std::vector<CallArgument> arguments,
                                           std::vector<std::uint32_t> capture_parameters = {},
                                           SourceLocation location = {});
    void return_values(std::vector<NodeId> values, SourceLocation location = {});
    [[nodiscard]] std::uint32_t add_capture(Parameter descriptor);
    [[nodiscard]] BlockId current_block() const;

    [[nodiscard]] NodeId append_node(Node node);
    void append_statement(Statement statement);
    [[nodiscard]] BlockId create_block();
    void push_block(BlockId block);
    void pop_block();

    [[nodiscard]] NodeId literal(runes::Type type, std::array<std::uint32_t, 4> words, SourceLocation location = {});
    [[nodiscard]] NodeId local(runes::Type type, std::optional<NodeId> initial, SourceLocation location);
    [[nodiscard]] NodeId definition(runes::Type type, NodeId initial, SourceLocation location = {});
    [[nodiscard]] NodeId unary(runes::UnaryOp op, NodeId value, runes::Type type, SourceLocation location = {});
    [[nodiscard]] NodeId binary(runes::BinaryOp op, NodeId lhs, NodeId rhs, runes::Type type,
                                SourceLocation location = {});
    [[nodiscard]] NodeId cast(NodeId value, runes::Type type, SourceLocation location = {});
    [[nodiscard]] NodeId intrinsic(runes::IntrinsicOp op, std::array<NodeId, 4> operands, runes::Type type,
                                   SourceLocation location = {});
    [[nodiscard]] NodeId bitcast(NodeId value, runes::Type type, SourceLocation location = {});
    [[nodiscard]] NodeId trace(std::uint32_t parameter, NodeId origin_tmin, NodeId direction_tmax, NodeId mask,
                               bool closest, SourceLocation location = {});
    [[nodiscard]] NodeId trace_result(NodeId trace, runes::TraceResultKind field, SourceLocation location = {});
    [[nodiscard]] NodeId construct(runes::Type type, std::array<NodeId, 4> components, std::uint32_t count,
                                   SourceLocation location = {});
    [[nodiscard]] NodeId extract(NodeId vector, std::uint32_t component, runes::Type type,
                                 SourceLocation location = {});
    [[nodiscard]] NodeId field(NodeId value, std::size_t member, SourceLocation location = {});
    [[nodiscard]] NodeId insert_field(NodeId value, std::size_t member, NodeId field, SourceLocation location = {});
    [[nodiscard]] NodeId builtin(NodeKind kind, std::uint32_t component, SourceLocation location = {});
    [[nodiscard]] NodeId stage_input(std::uint32_t location, runes::Type type, SourceLocation source_location);
    [[nodiscard]] NodeId buffer_size(std::uint32_t parameter, SourceLocation location);
    [[nodiscard]] NodeId buffer_read(std::uint32_t parameter, NodeId index, runes::Type type, SourceLocation location,
                                     std::uint32_t byte_offset = 0);
    [[nodiscard]] NodeId uniform_read(std::uint32_t parameter, runes::Type type, SourceLocation location,
                                      std::uint32_t byte_offset = 0);
    void buffer_write(std::uint32_t parameter, NodeId index, NodeId value, SourceLocation location,
                      std::uint32_t byte_offset = 0);
    [[nodiscard]] NodeId atomic_fetch_add(std::uint32_t parameter, NodeId index, NodeId value, runes::Type type,
                                          SourceLocation location);
    [[nodiscard]] NodeId texture_size(std::uint32_t parameter, std::uint32_t component, SourceLocation location);
    [[nodiscard]] NodeId texture_read(std::uint32_t parameter, NodeId coordinate, runes::Type type,
                                      SourceLocation location);
    [[nodiscard]] NodeId texture_sample_level(std::uint32_t texture_parameter, std::uint32_t sampler_parameter,
                                              NodeId uv, NodeId lod, runes::Type type, SourceLocation location);
    void texture_write(std::uint32_t parameter, NodeId coordinate, NodeId value, SourceLocation location);
    [[nodiscard]] std::uint32_t add_private(runes::Type type, std::uint32_t count, std::string name);
    [[nodiscard]] NodeId private_read(std::uint32_t allocation, NodeId index, runes::Type type, SourceLocation location,
                                      std::uint32_t byte_offset = 0);
    void private_write(std::uint32_t allocation, NodeId index, NodeId value, SourceLocation location,
                       std::uint32_t byte_offset = 0);
    void set_position(NodeId value, SourceLocation location);
    void set_varying(std::uint32_t location, NodeId value, SourceLocation source_location);
    void set_color(std::uint32_t attachment, NodeId value, SourceLocation source_location);
    [[nodiscard]] std::uint32_t add_shared(runes::Type type, std::uint32_t count, std::string name);
    [[nodiscard]] NodeId shared_read(std::uint32_t allocation, NodeId index, runes::Type type, SourceLocation location);
    void shared_write(std::uint32_t allocation, NodeId index, NodeId value, SourceLocation location);

    void assign(NodeId local, NodeId value, SourceLocation location);
    void barrier(SourceLocation location);
    void break_(SourceLocation location);
    void continue_(SourceLocation location);
    void return_(std::optional<NodeId> value, SourceLocation location);
};

} // namespace runes::ast
