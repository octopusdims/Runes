#include <runes/compiler.hpp>
#include "entry_cache.hpp"
#include "ir/uniformity.hpp"
#include <algorithm>
#include <map>
#include <unordered_set>

namespace runes::compiler {
namespace {
template<typename Function>
void collect_interface(const Function &function, EntrySignature &signature, std::unordered_set<const void *> &seen) {
    if (!seen.insert(&function).second) return;
    using NodeKind = decltype(function.nodes.front().kind);
    using StatementKind = decltype(function.blocks.front().statements.front().kind);
    for (const auto &node : function.nodes)
        if (node.kind == NodeKind::stage_input)
            signature.inputs.push_back({node.index, node.type, node.location});
    const auto walk = [&](auto &&self, std::uint32_t block) -> void {
        for (const auto &statement : function.block(block).statements) {
            signature.writes_position |= statement.kind == StatementKind::set_position;
            signature.writes_color |= statement.kind == StatementKind::set_color && statement.index == 0;
            if (statement.kind == StatementKind::set_varying) {
                const auto &value = function.node(statement.operands[0]);
                signature.varyings.push_back({statement.index, value.type, value.location});
            }
            if constexpr (std::same_as<Function, ast::Function>) {
                if (statement.kind == StatementKind::return_values) break;
                if (statement.kind == StatementKind::call)
                    collect_interface(*function.calls.at(statement.index).callee, signature, seen);
            }
            if (statement.body != ir::invalid_block) self(self, statement.body);
            if (statement.else_body != ir::invalid_block) self(self, statement.else_body);
        }
    };
    walk(walk, function.entry_block);
}
template<typename Function>
void collect_interface(const Function &function, EntrySignature &signature) {
    std::unordered_set<const void *> seen;
    collect_interface(function, signature, seen);
}
std::uint64_t identity(const PrepareRequest &request, const ir::EntryLayout &layout) {
    std::uint64_t hash = 0xcbf29ce484222325ull;
    const auto mix = [&](std::uint64_t value) {
        for (unsigned byte = 0; byte < 8; ++byte) {
            hash ^= (value >> (byte * 8)) & 255u;
            hash *= 0x100000001b3ull;
        }
    };
    mix(14); // Target-specific Auto policy and retained field ABI.
    mix(static_cast<unsigned>(request.call_policy));
    mix(request.device_functions);
    mix(request.auto_preserve);
    mix(static_cast<unsigned>(request.auto_profile));
    const auto &o = request.options;
    mix(o.enabled);
    mix(o.eliminate_dead_private_writes);
    mix(o.reuse_region_expressions);
    mix(o.immutable_fact_bytes);
    mix(o.max_specializations_per_region);
    mix(o.max_added_nodes);
    mix(o.max_added_statements);
    mix(o.max_growth_percent);
    mix(layout.parameter_indices.size());
    for (auto index : layout.parameter_indices) mix(index);
    mix(layout.capture_indices.size());
    for (auto index : layout.capture_indices) mix(index);
    mix(o.immutable_buffers.size());
    for (const auto &fact : o.immutable_buffers) {
        mix(fact.parameter_index);
        mix(static_cast<unsigned>(fact.type.scalar));
        mix(fact.type.lanes);
        mix(fact.type.columns);
        mix(fact.count);
        mix(fact.words.size());
        for (auto word : fact.words) mix(word);
    }
    return hash;
}
} // namespace
std::expected<EntryDescription, Error> describe_entry(const EntrySource &source, const ir::EntryLayout *layout) {
    EntryDescription result;
    auto status = std::visit([&](const auto &function) -> std::expected<void, Error> {
        if (!function)
            return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "entry source is empty"});
        if constexpr (std::same_as<typename std::decay_t<decltype(function)>::element_type, const ast::Function>) {
            auto description = ir::describe_entry(function, layout);
            if (!description) return std::unexpected(description.error());
            result.layout = std::move(description->layout);
            result.diagnostics = std::move(description->diagnostics);
        } else {
            if (layout)
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                    .message = "direct IR entries already have a logical parameter layout"});
            if (auto valid = ir::validate(*function); !valid) return valid;
            result.layout.parameters = function->parameters;
            for (std::uint32_t i = 0; i < function->parameters.size(); ++i)
                result.layout.parameter_indices.push_back(i);
        }
        result.signature.entry = function->entry;
        result.signature.dimensions = function->dimensions;
        result.signature.parameters = result.layout.parameters;
        if (function->entry != EntryKind::compute) collect_interface(*function, result.signature);
        return {};
    }, source);
    if (!status) return std::unexpected(status.error());
    return result;
}
std::expected<PreparedEntry, Error> prepare_entry(const PrepareRequest &request) {
    runes::detail::ArtifactStats stats;
    return prepare_cached_entry(request, nullptr, stats);
}
std::expected<PreparedEntry, Error> prepare_cached_entry(const PrepareRequest &request,
                                                        runes::detail::ShaderDiskCache *cache,
                                                        runes::detail::ArtifactStats &stats) {
    auto description = describe_entry(request.source, request.layout);
    if (!description) return std::unexpected(description.error());
    PreparedEntry result;
    result.signature = std::move(description->signature);
    if (request.options.enabled) {
        std::unordered_set<std::uint32_t> slots;
        for (const auto &fact : request.options.immutable_buffers) {
            if (fact.parameter_index >= result.signature.parameters.size())
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                    .message = "immutable facts refer to a missing parameter"});
            const auto &parameter = result.signature.parameters[fact.parameter_index];
            const auto lanes = fact.type.scalar_count();
            if (parameter.kind != ParameterKind::buffer || parameter.access != ResourceAccess::read ||
                parameter.element_type != fact.type || !lanes || fact.words.size() % lanes ||
                fact.words.size() / lanes != fact.count || !slots.insert(fact.parameter_index).second)
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                    .message = "invalid immutable buffer facts"});
            result.immutable_buffers.push_back(fact);
        }
    }
    if (const auto *ast = std::get_if<std::shared_ptr<const ast::Function>>(&request.source)) {
        auto lowered = ir::lower_entry(*ast, {.specialize_calls = request.options.enabled,
            .layout = &description->layout, .immutable_buffers = request.options.immutable_buffers,
            .call_policy = request.call_policy, .device_functions = request.device_functions,
            .auto_preserve = request.auto_preserve, .auto_profile = request.auto_profile});
        if (!lowered) return std::unexpected(lowered.error());
        result.function = std::move(lowered->function);
        result.translation = std::move(lowered->diagnostics);
    } else result.function = std::get<std::shared_ptr<const ir::Function>>(request.source);
    result.preparation_identity = identity(request, description->layout);
    auto prepared = prepare_cached_ir(result, request.options, cache, stats);
    if (!prepared) return std::unexpected(prepared.error());
    result.function = std::move(prepared->function);
    result.diagnostics = std::move(prepared->diagnostics);
    auto &features = result.requirements;
    features.full_threadgroups = ir::detail::requires_full_threadgroups(*result.function);
    for (const auto &node : result.function->nodes) {
        features.subgroup_size |= node.kind == ir::NodeKind::subgroup_size;
        features.subgroup_lane_id |= node.kind == ir::NodeKind::subgroup_lane_id;
        features.subgroup_sum |= node.kind == ir::NodeKind::subgroup_sum;
        features.ray_tracing |= node.kind == ir::NodeKind::trace_closest || node.kind == ir::NodeKind::trace_occluded;
        features.float_atomic_add |= node.kind == ir::NodeKind::atomic_fetch_add && node.type == type_of<float>();
    }
    return result;
}
std::expected<void, Error> validate_graphics_pipeline(const EntrySignature &vertex,
    const EntrySignature &fragment, const VertexLayout &layout) {
    if (vertex.entry != EntryKind::vertex || fragment.entry != EntryKind::fragment)
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
            .message = "graphics pipeline requires vertex and fragment entries"});
    if (!vertex.writes_position || !fragment.writes_color)
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
            .message = "graphics stages must write Position and color attachment 0"});
    if (!layout.stride())
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "vertex layout stride must be positive"});
    std::map<unsigned, VertexAttributeDesc> attributes;
    for (const auto &a : layout.attributes())
        if (!attributes.emplace(a.location, a).second)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                .message = "vertex layout contains a duplicate location"});
    for (const auto &input : vertex.inputs) {
        auto a = attributes.find(input.location);
        if (a == attributes.end() || a->second.type != input.type)
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                .message = "vertex attribute location/type mismatch", .location = input.source});
        const auto size = input.type.storage_scalar_count() * (input.type.is_bool() ? 1u : 4u);
        if (a->second.offset > layout.stride() || size > layout.stride() - a->second.offset)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                .message = "vertex attribute exceeds the declared stride", .location = input.source});
    }
    for (const auto &input : fragment.inputs) {
        auto v = std::find_if(vertex.varyings.begin(), vertex.varyings.end(),
            [&](const auto &field) { return field.location == input.location && field.type == input.type; });
        if (v == vertex.varyings.end())
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                .message = "fragment varying is not produced with the same type by the vertex stage", .location = input.source});
    }
    return {};
}
std::expected<void, Error> validate_graphics_pipeline(const ir::Function &vertex,
    const ir::Function &fragment, const VertexLayout &layout) {
    if (auto valid = ir::validate(vertex); !valid) return valid;
    if (auto valid = ir::validate(fragment); !valid) return valid;
    EntrySignature vs{.entry = vertex.entry}, fs{.entry = fragment.entry};
    collect_interface(vertex, vs);
    collect_interface(fragment, fs);
    return validate_graphics_pipeline(vs, fs, layout);
}
} // namespace runes::compiler
