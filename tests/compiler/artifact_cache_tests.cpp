#include "codegen/compute_cache.hpp"
#include "compiler/entry_cache.hpp"

#include <runes/dsl.hpp>
#include <fstream>
#include <iostream>

struct CachePair {
    unsigned a, b;
};
RUNES_STRUCT(CachePair, a, b);

using namespace runes;
namespace {
namespace fs = std::filesystem;
using detail::ArtifactStats;
using detail::ShaderDiskCache;

template <typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
void check(bool result, const char *message) {
    if (!result) throw std::runtime_error(message);
}
void corrupt(const fs::path &path, const char *extension) {
    for (const auto &item : fs::directory_iterator(path)) {
        if (item.path().extension() != extension) continue;
        std::fstream data(item.path(), std::ios::in | std::ios::out | std::ios::binary);
        data.seekg(-1, std::ios::end);
        const auto previous = data.get();
        data.seekp(-1, std::ios::end);
        data.put(static_cast<char>(previous ^ 1));
        check(bool(data), "failed to damage artifact");
        return;
    }
    throw std::runtime_error("artifact missing");
}

compiler::PreparedEntry prepare(const fs::path &path, const compiler::PrepareRequest &request, bool hit) {
    ShaderDiskCache disk({path}, ".rnvk");
    ArtifactStats stats;
    auto result = require(compiler::prepare_cached_entry(request, &disk, stats));
    check(stats.hit == hit && stats.lookup_ms && stats.build_ms.has_value() != hit,
          "incorrect optimized IR lookup result");
    if (hit)
        check(result.diagnostics.optimization_passes.empty() && !result.diagnostics.optimization_ms &&
                  result.diagnostics.exit_reason == ir::PipelineExitReason::cache_hit &&
                  std::string_view(ir::to_string(result.diagnostics.exit_reason)) == "cache-hit" &&
                  result.diagnostics.optimized.nodes == result.function->nodes.size(),
              "IR hit lost measurements or replayed previous work");
    return result;
}

void process_lookup(bool warm) {
    // Aggregate resource bindings contain process-local layout pointers.
    // Both IR and backend reflection must use the current process's types.
    Callable<CachePair(unsigned)> pair = [](UInt i) { return Value<CachePair>{i, ~i}; };
    Kernel1D kernel = [pair](BufferWrite<CachePair> out) {
        auto p = pair(dispatch_id().x);
        out.write(p.a, p);
    };
    auto path = fs::current_path();
    auto entry = prepare(path, {.source = kernel.ast_ptr(), .call_policy = CallPolicy::Preserve}, warm);
    check(!entry.function->module.functions.empty(), "cache process fixture lost retained calls");
    check(entry.function->parameters.at(0).element_type.aggregate == type_of<CachePair>().aggregate,
          "could not resolve the current aggregate type");
#ifdef RUNES_TEST_SPIRV
    ShaderDiskCache vulkan({path}, ".rnvk");
    ArtifactStats spirv_stats;
    auto spv = require(codegen::detail::cached_spirv(&vulkan, *entry.function, entry.preparation_identity, {}, spirv_stats));
    check(spv.parameters.at(0).element_type.aggregate == type_of<CachePair>().aggregate,
          "could not resolve the reflected SPIR-V aggregate type");
    check(spirv_stats.hit == warm, "unexpected cross-process SPIR-V cache status");
#endif
#ifdef RUNES_TEST_MSL
    ShaderDiskCache metal({path}, ".rnmetal");
    ArtifactStats msl_stats;
    (void)require(codegen::detail::cached_msl(&metal, *entry.function, entry.preparation_identity, {}, msl_stats));
    check(msl_stats.hit == warm, "unexpected cross-process MSL cache status");
#endif
}

void exercise(const fs::path &path) {
    Callable<unsigned(unsigned)> twice = [](UInt x) { return x + x; };
    Kernel1D kernel = [twice](BufferRead<unsigned> in, BufferWrite<unsigned> out) {
        const auto i = dispatch_id().x;
        out.write(i, twice(in.read(i)) + twice(i));
    };
    compiler::PrepareRequest request{.source = kernel.ast_ptr(), .call_policy = CallPolicy::Preserve};
    auto cold = prepare(path, request, false);
    check(!cold.function->module.functions.empty(), "fixture did not retain calls");
    const auto warm = prepare(path, request, true);
    check(ir::stable_hash(*cold.function) == ir::stable_hash(*warm.function) &&
              cold.function->module.calls.size() == warm.function->module.calls.size(),
          "IR round trip lost function metadata");
    corrupt(path, ".rnir");
    (void)prepare(path, request, false);
    (void)prepare(path, request, true);
    // A direct IR entry may have been rebuilt at a different address, from a
    // different file. Rebind source locations instead of restoring old paths.
    auto relocated = std::make_shared<ir::Function>(*warm.function);
    for (auto &n : relocated->nodes) n.location.file = "before.cpp";
    compiler::PrepareRequest direct_ir{.source = std::shared_ptr<const ir::Function>{relocated},
                                      .options = {.max_growth_percent = 19},
                                      .call_policy = CallPolicy::Preserve};
    (void)prepare(path, direct_ir, false);
    for (auto &n : relocated->nodes) n.location.file = "after.cpp";
    auto reloaded = prepare(path, direct_ir, true);
    check(reloaded.function->nodes.front().location.file == "after.cpp", "stale source location in restored IR");
    request.call_policy = CallPolicy::Inline;
    check(prepare(path, request, false).function->module.functions.empty(), "policy reused stale helpers");
    request.options.max_growth_percent = 17;
    (void)prepare(path, request, false);
    std::vector facts{ir::ImmutableBufferFacts{0, type_of<unsigned>(), 1, {1}}};
    request.options.immutable_buffers = facts;
    (void)prepare(path, request, false);
    facts[0].words[0] = 2;
    (void)prepare(path, request, false);
    (void)prepare(path, request, true);

    ShaderDiskCache disabled({path, 0}, ".rnvk");
    ArtifactStats skipped;
    (void)require(compiler::prepare_cached_entry(request, &disabled, skipped));
    check(!skipped.hit && !skipped.lookup_ms, "disabled cache issued an IR lookup");
#ifdef RUNES_TEST_SPIRV
    const auto spirv = [&](bool hit, bool immutable = true) {
        ShaderDiskCache disk({path}, ".rnvk");
        ArtifactStats stats;
        auto artifact = require(codegen::detail::cached_spirv(&disk, *warm.function, warm.preparation_identity,
                                                             {.immutable_locals = immutable}, stats));
        check(stats.hit == hit && stats.lookup_ms && stats.build_ms.has_value() != hit,
              "incorrect SPIR-V lookup result");
        return artifact;
    };
    const auto spv = spirv(false), cached = spirv(true);
    check(cached.words == spv.words && cached.assembly == spv.assembly &&
              cached.parameters.size() == spv.parameters.size() &&
              cached.local_storage.function_variables == spv.local_storage.function_variables,
          "SPIR-V round trip changed artifact");
    corrupt(path, ".rnspv");
    (void)spirv(false);
    (void)spirv(true);
    (void)spirv(false, false);
#endif
#ifdef RUNES_TEST_MSL
    const auto msl = [&](bool hit, bool indirect = false) {
        ShaderDiskCache disk({path}, ".rnmetal");
        ArtifactStats stats;
        auto artifact = require(codegen::detail::cached_msl(&disk, *warm.function, warm.preparation_identity,
                                                           {.force_argument_buffer = indirect}, stats));
        check(stats.hit == hit && stats.lookup_ms && stats.build_ms.has_value() != hit &&
                  artifact.bindings.uses_argument_buffer == indirect,
              "incorrect MSL lookup result or binding layout");
        return artifact;
    };
    const auto direct = msl(false);
    check(direct.source == msl(true).source, "MSL round trip changed source");
    corrupt(path, ".rnmsl");
    (void)msl(false);
    (void)msl(true);
    (void)msl(false, true);
    (void)msl(true, true);
#endif
}
} // namespace

int main(int argc, char **argv) try {
    if (argc == 2) {
        const std::string_view mode = argv[1];
        check(mode == "--cold" || mode == "--warm", "unknown artifact cache mode");
        process_lookup(mode == "--warm");
        return 0;
    }
    const auto path = fs::temp_directory_path() /
        ("runes-artifact-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(path), "could not create isolated cache directory");
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{path};
    exercise(path);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
