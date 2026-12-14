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
    [[nodiscard]] ExprId add_value_parameter(runes::Type type, bool reference, SourceLocation location = {});
    void add_resource_parameter(std::uint32_t parameter);
    [[nodiscard]] std::vector<ExprId> call(std::shared_ptr<const Function> callee, std::vector<CallArgument> arguments,
                                           std::vector<std::uint32_t> capture_parameters = {},
                                           SourceLocation location = {}, std::optional<CallPolicy> policy = {});
    void return_values(std::vector<ExprId> values, SourceLocation location = {});
    [[nodiscard]] std::uint32_t add_capture(Parameter descriptor);
    [[nodiscard]] BlockId current_block() const;

    [[nodiscard]] ExprId append_node(Expression node);
    void append_statement(Statement statement);
    [[nodiscard]] BlockId create_block();
    void push_block(BlockId block);
    void pop_block();

    [[nodiscard]] ExprId literal(runes::Type type, std::array<std::uint32_t, 4> words, SourceLocation location = {});
    [[nodiscard]] ExprId local(runes::Type type, std::optional<ExprId> initial, SourceLocation location);
    [[nodiscard]] ExprId definition(runes::Type type, ExprId initial, SourceLocation location = {});
    [[nodiscard]] ExprId unary(runes::UnaryOp op, ExprId value, runes::Type type, SourceLocation location = {});
    [[nodiscard]] ExprId binary(runes::BinaryOp op, ExprId lhs, ExprId rhs, runes::Type type,
                                SourceLocation location = {});
    [[nodiscard]] ExprId cast(ExprId value, runes::Type type, SourceLocation location = {});
    [[nodiscard]] ExprId intrinsic(runes::IntrinsicOp op, std::array<ExprId, 4> operands, runes::Type type,
                                   SourceLocation location = {});
    [[nodiscard]] ExprId bitcast(ExprId value, runes::Type type, SourceLocation location = {});
    [[nodiscard]] ExprId trace(std::uint32_t parameter, ExprId origin_tmin, ExprId direction_tmax, ExprId mask,
                               bool closest, SourceLocation location = {});
    [[nodiscard]] ExprId trace_result(ExprId trace, runes::TraceResultKind field, SourceLocation location = {});
    [[nodiscard]] ExprId construct(runes::Type type, std::array<ExprId, 4> components, std::uint32_t count,
                                   SourceLocation location = {});
    [[nodiscard]] ExprId extract(ExprId vector, std::uint32_t component, runes::Type type,
                                 SourceLocation location = {});
    [[nodiscard]] ExprId field(ExprId value, std::size_t member, SourceLocation location = {});
    [[nodiscard]] ExprId insert_field(ExprId value, std::size_t member, ExprId field, SourceLocation location = {});
    [[nodiscard]] ExprId builtin(ExpressionKind kind, std::uint32_t component, SourceLocation location = {});
    [[nodiscard]] ExprId stage_input(std::uint32_t location, runes::Type type, SourceLocation source_location);
    [[nodiscard]] ExprId buffer_size(std::uint32_t parameter, SourceLocation location);
    [[nodiscard]] ExprId buffer_read(std::uint32_t parameter, ExprId index, runes::Type type, SourceLocation location,
                                     std::uint32_t byte_offset = 0);
    [[nodiscard]] ExprId uniform_read(std::uint32_t parameter, runes::Type type, SourceLocation location,
                                      std::uint32_t byte_offset = 0);
    void buffer_write(std::uint32_t parameter, ExprId index, ExprId value, SourceLocation location,
                      std::uint32_t byte_offset = 0);
    [[nodiscard]] ExprId atomic_fetch_add(std::uint32_t parameter, ExprId index, ExprId value, runes::Type type,
                                          SourceLocation location);
    [[nodiscard]] ExprId texture_size(std::uint32_t parameter, std::uint32_t component, SourceLocation location);
    [[nodiscard]] ExprId texture_read(std::uint32_t parameter, ExprId coordinate, runes::Type type,
                                      SourceLocation location);
    [[nodiscard]] ExprId texture_sample_level(std::uint32_t texture_parameter, std::uint32_t sampler_parameter,
                                              ExprId uv, ExprId lod, runes::Type type, SourceLocation location,
                                              ExprId texture_index = invalid_expr);
    void texture_write(std::uint32_t parameter, ExprId coordinate, ExprId value, SourceLocation location);
    [[nodiscard]] std::uint32_t add_private(runes::Type type, std::uint32_t count, std::string name);
    [[nodiscard]] ExprId private_read(std::uint32_t allocation, ExprId index, runes::Type type, SourceLocation location,
                                      std::uint32_t byte_offset = 0);
    void private_write(std::uint32_t allocation, ExprId index, ExprId value, SourceLocation location,
                       std::uint32_t byte_offset = 0);
    void set_position(ExprId value, SourceLocation location);
    void set_varying(std::uint32_t location, ExprId value, SourceLocation source_location);
    void set_color(std::uint32_t attachment, ExprId value, SourceLocation source_location);
    [[nodiscard]] std::uint32_t add_shared(runes::Type type, std::uint32_t count, std::string name);
    [[nodiscard]] ExprId shared_read(std::uint32_t allocation, ExprId index, runes::Type type, SourceLocation location);
    void shared_write(std::uint32_t allocation, ExprId index, ExprId value, SourceLocation location);

    void assign(ExprId local, ExprId value, SourceLocation location);
    void barrier(SourceLocation location);
    void break_(SourceLocation location);
    void continue_(SourceLocation location);
    void return_(std::optional<ExprId> value, SourceLocation location);
};

} // namespace runes::ast
