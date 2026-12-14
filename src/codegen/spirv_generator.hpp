#pragma once

#include <runes/codegen/spirv.hpp>
#include "ir/evaluation_cache.hpp"
#include "tile_matmul.hpp"
#include <array>
#include <functional>
#include <map>
#include <optional>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace runes::codegen::detail {
using T = runes::Type;
using S = runes::ScalarKind;
constexpr T u32{S::u32}, i32{S::i32}, f32{S::f32}, boolean{S::bool_};

// Reverse lookup is separate from declaration interning: IDs and declaration order
// remain owned by SpirvGenerator. At most the two operand names can match.
using SpirvConstantKey = std::pair<T, std::uint32_t>;
struct SpirvConstantMatches {
    std::array<std::pair<SpirvConstantKey, std::string>, 2> entries{};
    std::size_t count{};
    auto begin() const { return entries.begin(); }
    auto end() const { return entries.begin() + count; }
};

template <class Index>
SpirvConstantMatches matching_spirv_constants(const Index &index, T type, const std::string &x, const std::string &y) {
    SpirvConstantMatches candidates;
    const auto add = [&](const std::string &name) {
        if (const auto it = index.find(name); it != index.end() && it->second.first == type)
            candidates.entries[candidates.count++] = {it->second, name};
    };
    add(x);
    if (y != x) add(y);
    // Preserve the old forward map's first-match choice, not operand order.
    if (candidates.count == 2 && candidates.entries[1].first < candidates.entries[0].first)
        std::swap(candidates.entries[0], candidates.entries[1]);
    return candidates;
}

// A single generator owns all IDs, caches, resource reflection and output streams.
class SpirvGenerator {
    friend class SpirvCurveEmitter;
    const ir::Function &f;
    const SpirvOptions &options;
    SpirvArtifact artifact;
    std::ostringstream declarations, annotations, body;
    std::map<T, std::string> types;
    std::map<std::string, std::string> pointers, nulls, arrays;
    using ConstantKey = SpirvConstantKey;
    using ConstantCandidates = SpirvConstantMatches;
    std::map<ConstantKey, std::string> constants;
    std::unordered_map<std::string, ConstantKey> constant_keys;
    ConstantCandidates matching_constants(T t, const std::string &x, const std::string &y) const;

    std::vector<std::string> interfaces, args, image_types, locals, private_arrays, shared_arrays;
    std::map<ir::NodeId, std::string> ray_queries;
    std::map<ir::NodeId, std::array<std::string, 4>> ray_results;
    std::map<std::uint32_t, std::string> varyings;
    std::vector<std::pair<std::string, std::string>> loops;
    std::string global_id, local_id, group_id, vertex_id, instance_id, position, color, active;
    std::string subgroup_size_id, subgroup_lane_id;
    std::uint32_t next{0};
    bool terminated{false};
    bool uses_math{false};
    bool uses_ray_query{false};
    std::string curve_function;
    struct Helper {
        std::string name, return_type, signature;
    };
    std::vector<Helper> helpers;
    std::map<std::string, std::string> helper_types;
    // Frame 0 is the entry. Helper i owns frame i + 1.
    std::vector<std::vector<ir::NodeId>> frame_locals;
    std::optional<std::size_t> current_helper;
    ir::detail::EvaluationCache<std::string> expression_cache;
    std::vector<bool> immutable_locals;
    std::vector<std::string> immutable_values;
    std::vector<bool> float_atomic_buffers;
    detail::TileMatrixStorage matrices;
    std::string current_block, half_type, matrix_a_type, matrix_b_type, matrix_c_type, matrix_zero;
    std::string matrix_a, matrix_b, matrix_output, subgroup_id;

    static constexpr std::size_t selection_budget = 16;

    void classify_locals();
    void emit_locals(std::size_t frame);
    std::string helper_type(const std::string &declaration);
    void emit_helpers();
    void emit_call(const ir::CallSite &site);
    void emit_return();
    std::string id();
    std::string type(T t);
    std::string pointer(const std::string &t, const std::string &storage);
    std::string zero(const std::string &t);
    std::string constant(std::uint32_t word, T t = u32);
    std::string result(const std::string &op, const std::string &tid, const std::string &operands = {});
    std::string value(const std::string &op, T t, const std::string &operands);
    std::string extract(T t, const std::string &v, unsigned component);
    std::string load(T t, const std::string &p);
    void store(const std::string &p, const std::string &v);
    void label(const std::string &l);
    void branch(const std::string &l);
    std::string global(const std::string &tid, const std::string &storage, const std::string &name = {});
    std::string builtin(T t, const char *semantic);
    std::string cast(T from, T to, const std::string &v);
    std::string strict_float_compare(runes::BinaryOp op, T t, const std::string &x, const std::string &y);
    std::string word_pointer(const std::string &buffer, const std::string &index,
                             const char *storage = "StorageBuffer");
    std::string float_pointer(const std::string &buffer, const std::string &index);
    std::string word(const std::string &buffer, const std::string &index);
    std::string add(const std::string &a, std::uint32_t b);
    std::string storage_read(T t, const std::string &buffer, const std::string &byte_offset, bool unaligned = false,
                             bool word_bool = false, bool push_constant = false);
    void storage_write(T t, const std::string &buffer, const std::string &index, const std::string &v);
    std::string array_type(const std::string &tid, std::uint32_t count);
    std::string array_type(T t, std::uint32_t count);
    std::string array_pointer(bool shared, unsigned index, const std::string &element);
    std::string binary(runes::BinaryOp op, T a, T b, T out, std::string x, std::string y);
    const SpirvVarying &varying(unsigned index) const;
    static T io_type(T t);
    std::string accurate_acos(T t, const std::string &x);
    std::string expression(ir::NodeId id_);
    std::string emit_expression(ir::NodeId id_);
    bool speculatable(ir::NodeId node, std::size_t &cost) const;
    const ir::Statement *selection_assignment(ir::BlockId block) const;
    bool select_assignment(const ir::Statement &s, const std::string &condition);
    void selection(const std::string &condition, const std::function<void()> &yes,
                   const std::function<void()> &no = {});
    void block(ir::BlockId b);
    void indexed_loop(const std::string &start, std::uint32_t end, std::uint32_t step,
                      const std::function<void(const std::string &)> &emit);
    std::string matrix_pointer(const std::string &array, const std::string &element, bool half);
    void matrix_barrier();
    void tile_dot(const ir::Statement &statement);
    void statement(const ir::Statement &s);
    void trace(const ir::Node &node);
    void emit_curve_function();
    std::string curve_candidate(const std::string &table, const std::string &query, const std::string &minimum,
                                const std::string &maximum);
    std::string curve_word(const std::string &buffer,const std::string &index);
    std::string curve_vector(const std::string &buffer,const std::string &index);
    void resource(const std::string &n, SpirvResourceKind kind, unsigned binding, bool float_buffer = false);

  public:
    SpirvGenerator(const ir::Function &function, const SpirvOptions &o);
    SpirvArtifact generate();
};
} // namespace runes::codegen::detail
