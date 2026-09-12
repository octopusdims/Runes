#pragma once

#include <functional>
#include <optional>
#include <sstream>
#include <unordered_map>
#include <runes/ir.hpp>

namespace runes::codegen::detail {

[[nodiscard]] std::string msl_type(ir::Type type);

// Shared by compute and raster. Each use emits a sequenced comma expression,
// so loop conditions are recomputed on every iteration, including continue.
// Every use has distinct temporaries to avoid unsequenced writes in arguments.
class MslExpressions {
    const ir::Function &_function;
    std::optional<Error> &_error;
    std::function<std::string(const ir::Node &)> _stage_input;
    std::unordered_map<ir::NodeId, std::string> _values;
    std::vector<std::pair<ir::Type, std::string>> _temporaries;
    std::ostringstream _clauses;

    std::string constant(const ir::Node &node);
    std::string emit_node(ir::NodeId id);
    std::string reference(ir::NodeId id);

public:
    MslExpressions(const ir::Function &function, std::optional<Error> &error,
                   std::function<std::string(const ir::Node &)> stage_input = {})
        : _function{function}, _error{error}, _stage_input{std::move(stage_input)} {}
    [[nodiscard]] std::string expression(ir::NodeId id);
    [[nodiscard]] std::string declarations(std::size_t depth) const;
};

} // namespace runes::codegen::detail
