#include "entry_cache.hpp"
#include "ir/passes/prepare.hpp"

#include <algorithm>
#include <map>
#include <tuple>

namespace runes::compiler {
namespace {
using runes::detail::ArtifactReader;
using runes::detail::ArtifactWriter;

// Cached code may move between process address spaces or be compiled from
// different source lines. Restore locations and aggregate layout pointers
// from the current, validated input, addressed by stable traversal indices.
struct SourceMap {
    std::vector<const SourceLocation *> locations{nullptr};
    std::vector<Type> aggregates;
    using Site = std::tuple<std::string_view, std::uint_least32_t, std::uint_least32_t, std::string_view>;
    std::map<Site, std::uint32_t> indices;

    static Site site(const SourceLocation &s) { return {s.file, s.line, s.column, s.function}; }

    explicit SourceMap(const ir::Function &f, bool writing) {
        const auto note_type = [&](Type t) {
            if (t.is_aggregate() && std::find(aggregates.begin(), aggregates.end(), t) == aggregates.end())
                aggregates.push_back(t);
        };
        for (const auto &p : f.parameters) note_type(p.element_type);
        for (const auto &a : f.private_allocations) note_type(a.element_type);
        for (const auto &a : f.shared_allocations) note_type(a.element_type);
        for (const auto &n : f.nodes) {
            note_type(n.type);
            locations.push_back(&n.location);
        }
        for (const auto &b : f.blocks)
            for (const auto &s : b.statements) locations.push_back(&s.location);
        if (writing)
            for (std::size_t i = 1; i < locations.size(); ++i)
                indices.try_emplace(site(*locations[i]), static_cast<std::uint32_t>(i));
    }
    std::uint32_t index(const SourceLocation &s) const {
        auto found = indices.find(site(s));
        return found == indices.end() ? 0 : found->second;
    }
    SourceLocation location(ArtifactReader &r) const {
        const auto i = r.word();
        return i ? *locations.at(i) : SourceLocation{};
    }
    void write_type(ArtifactWriter &w, Type t) const {
        w.byte(static_cast<std::uint8_t>(t.scalar));
        w.byte(t.lanes);
        w.byte(t.columns);
        w.byte(t.is_aggregate());
        if (t.is_aggregate()) {
            const auto found = std::find(aggregates.begin(), aggregates.end(), t);
            if (found == aggregates.end()) throw std::invalid_argument("unknown aggregate");
            w.count(found - aggregates.begin());
        }
    }
    Type read_type(ArtifactReader &r) const {
        Type t{r.enumeration(ScalarKind::f32), r.byte(), r.byte()};
        if (r.boolean()) t.aggregate = aggregates.at(r.word()).aggregate;
        return t;
    }
};

void write_ir(ArtifactWriter &w, const ir::Function &source, const ir::Function &f) {
    const SourceMap map(source, true);
    w.word(f.entry_block);
    const auto allocations = [&](const auto &list) {
        w.count(list.size());
        for (const auto &a : list) {
            map.write_type(w, a.element_type);
            w.word(a.count);
            w.string(a.name);
        }
    };
    allocations(f.private_allocations);
    allocations(f.shared_allocations);
    w.count(f.nodes.size());
    for (const auto &n : f.nodes) {
        w.byte(static_cast<std::uint8_t>(n.kind));
        map.write_type(w, n.type);
        for (auto v : n.operands) w.word(v);
        for (auto v : n.immediate) w.word(v);
        w.word(n.index);
        w.byte(static_cast<std::uint8_t>(n.unary));
        w.byte(static_cast<std::uint8_t>(n.binary));
        w.byte(static_cast<std::uint8_t>(n.intrinsic));
        w.byte(n.immutable);
        w.word(map.index(n.location));
    }
    w.count(f.blocks.size());
    for (const auto &block : f.blocks) {
        w.count(block.statements.size());
        for (const auto &s : block.statements) {
            w.byte(static_cast<std::uint8_t>(s.kind));
            for (auto v : s.operands) w.word(v);
            w.word(s.body);
            w.word(s.else_body);
            w.word(s.index);
            w.word(s.byte_offset);
            w.word(map.index(s.location));
        }
    }
    w.count(f.tile_dots.size());
    for (const auto &t : f.tile_dots) {
        w.word(t.shared_a);
        w.word(t.shared_b);
        w.word(t.private_output);
        w.word(t.m);
        w.word(t.n);
        w.word(t.k);
        w.word(t.group_size);
        w.byte(t.fp16_inputs);
    }
    w.count(f.module.functions.size());
    for (const auto &fn : f.module.functions) {
        w.word(fn.entry_block);
        w.words(fn.parameters);
        w.word(fn.value_count);
        w.word(fn.reference_count);
        w.words(fn.resources);
    }
    w.count(f.module.calls.size());
    for (const auto &site : f.module.calls) {
        w.word(site.function);
        w.words(site.arguments);
    }
}

ir::PreparedFunction read_ir(ArtifactReader &r, const compiler::PreparedEntry &entry) {
    const auto &source = *entry.function;
    const SourceMap map(source, false);
    auto f = std::make_shared<ir::Function>();
    f->name = source.name;
    f->entry = source.entry;
    f->dimensions = source.dimensions;
    f->block_size = source.block_size;
    f->parameters = source.parameters;
    f->entry_block = r.word();
    const auto allocations = [&](auto &list) {
        list.resize(r.count(12));
        for (auto &a : list) {
            a.element_type = map.read_type(r);
            a.count = r.word();
            a.name = r.string();
        }
    };
    allocations(f->private_allocations);
    allocations(f->shared_allocations);
    f->nodes.resize(r.count(49));
    std::uint32_t id{};
    for (auto &n : f->nodes) {
        n.id = id++;
        n.kind = r.enumeration(ir::NodeKind::aggregate_insert);
        n.type = map.read_type(r);
        for (auto &v : n.operands) v = r.word();
        for (auto &v : n.immediate) v = r.word();
        n.index = r.word();
        n.unary = r.enumeration(UnaryOp::bit_not);
        n.binary = r.enumeration(BinaryOp::shift_right);
        n.intrinsic = r.enumeration(IntrinsicOp::abs);
        n.immutable = r.boolean();
        n.location = map.location(r);
    }
    f->blocks.resize(r.count(4));
    id = 0;
    for (auto &block : f->blocks) {
        block.id = id++;
        block.statements.resize(r.count(37));
        for (auto &s : block.statements) {
            s.kind = r.enumeration(ir::StatementKind::call);
            for (auto &v : s.operands) v = r.word();
            s.body = r.word();
            s.else_body = r.word();
            s.index = r.word();
            s.byte_offset = r.word();
            s.location = map.location(r);
        }
    }
    f->tile_dots.resize(r.count(29));
    for (auto &t : f->tile_dots) {
        t.shared_a = r.word();
        t.shared_b = r.word();
        t.private_output = r.word();
        t.m = r.word();
        t.n = r.word();
        t.k = r.word();
        t.group_size = r.word();
        t.fp16_inputs = r.boolean();
    }
    f->module.functions.resize(r.count(20));
    for (auto &fn : f->module.functions) {
        fn.entry_block = r.word();
        fn.parameters = r.words();
        fn.value_count = r.word();
        fn.reference_count = r.word();
        fn.resources = r.words();
    }
    f->module.calls.resize(r.count(8));
    for (auto &call : f->module.calls) {
        call.function = r.word();
        call.arguments = r.words();
    }
    r.require(r.data.empty() && ir::validate(*f).has_value());
    // The lookup time covers decoding and validation. Pass timings must
    // describe this request, not the process that populated the cache.
    ir::PreparedFunction result;
    result.diagnostics.optimization_enabled = true;
    result.diagnostics.exit_reason = ir::PipelineExitReason::cache_hit;
    result.diagnostics.expanded = entry.translation ? entry.translation->expanded : ir::measure(source);
    result.diagnostics.optimized = ir::measure(*f);
    result.function = std::move(f);
    return result;
}
} // namespace

std::expected<ir::PreparedFunction, Error>
prepare_cached_ir(const PreparedEntry &entry, const ir::OptimizationOptions &options,
                  runes::detail::ShaderDiskCache *cache, runes::detail::ArtifactStats &stats) {
    const auto prepare = [&] {
        return entry.translation
                   ? ir::detail::prepare_validated_function(entry.function, options, entry.translation->expanded)
                   : ir::prepare_function(entry.function, options);
    };
    if (!cache || !options.enabled || entry.function->entry != EntryKind::compute) return prepare();
    return runes::detail::cached_artifact(
        cache, ".rnir", stats,
        [&](ArtifactWriter &key) {
            // Lowering has resolved per-site calls, aliases and argument layout.
            // The preparation identity also covers optimization policy and
            // immutable specialization facts, even when the IR looks identical.
            key.program("compute-optimized-ir/1", *entry.function, entry.preparation_identity);
        },
        [&](ArtifactReader &r) { return read_ir(r, entry); }, prepare,
        [&](ArtifactWriter &w, const ir::PreparedFunction &result) { write_ir(w, *entry.function, *result.function); });
}

} // namespace runes::compiler
