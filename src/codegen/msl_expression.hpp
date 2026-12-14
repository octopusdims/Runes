#pragma once

#include <functional>
#include <optional>
#include <sstream>
#include <runes/ir.hpp>
#include "ir/evaluation_cache.hpp"

namespace runes::codegen::detail {

[[nodiscard]] std::string msl_type(runes::Type type);
[[nodiscard]] std::string msl_storage_type(runes::Type type);
[[nodiscard]] const char *msl_texture_access_name(runes::ResourceAccess access, bool sampled);
[[nodiscard]] std::string msl_storage_reference(const ir::Function &function, std::uint32_t parameter,
                                                const std::string &index, runes::Type type, std::uint32_t offset);
[[nodiscard]] std::string msl_private_declarations(const ir::Function &function, std::size_t depth);
[[nodiscard]] std::string msl_private_initialization(const ir::Function &function, std::size_t depth);

inline std::string msl_texture_table_type(std::uint32_t count) {
    return "array<texture2d<float, access::sample>, " + std::to_string(count) + ">";
}

// Declare ordinary numeric locals at function entry to avoid a suspected Metal
// compiler miscompilation of loop exits across declarations. Register only locals
// encountered during emission: unreachable statement operands may be unvalidated.
// Initialization, including zero initialization on loop reentry, stays in place.
class MslLocals {
    const ir::Function &_function;
    std::vector<bool> _used;

  public:
    explicit MslLocals(const ir::Function &function) : _function{function}, _used(function.nodes.size()) {}
    void add(ir::NodeId id) { _used[id] = true; }
    [[nodiscard]] std::string declarations(std::size_t depth) const;
};

// Shared by compute and raster. Each use emits a sequenced comma expression,
// so loop conditions are recomputed on every iteration, including continue.
// Every use has distinct temporaries to avoid unsequenced writes in arguments.
class MslExpressions {
    const ir::Function &_function;
    std::optional<Error> &_error;
    std::function<std::string(const ir::Node &)> _stage_input;
    bool _fast_math;
    ir::detail::EvaluationCache<std::string> _values;
    struct Temporary {
        runes::Type type;
        std::string name;
        bool materialized;
    };
    std::vector<Temporary> _temporaries;
    std::ostringstream _clauses;

    std::string constant(const ir::Node &node);
    std::string emit_node(ir::NodeId id);
    std::string reference(ir::NodeId id);
    std::string temporary(runes::Type type, std::string expression, bool materialized = false);
    std::string strict_float_compare(runes::BinaryOp op, runes::Type type, std::string x, std::string y,
                                     bool zero_left = false, bool zero_right = false);

  public:
    MslExpressions(const ir::Function &function, std::optional<Error> &error,
                   std::function<std::string(const ir::Node &)> stage_input = {}, bool fast_math = false)
        : _function{function}, _error{error}, _stage_input{std::move(stage_input)}, _fast_math{fast_math} {}
    [[nodiscard]] std::string expression(ir::NodeId id);
    [[nodiscard]] std::string declarations(std::size_t depth) const;
};

} // namespace runes::codegen::detail
