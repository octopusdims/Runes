#include <runes/graphics/device.hpp>
#include "runtime/compiler.hpp"
#include <chrono>

namespace runes::graphics {
std::expected<std::shared_ptr<RenderPipelineImpl>, Error> Device::compile_entries(
    const RecordedEntry &vertex, const RecordedEntry &fragment, VertexLayout layout,
    PipelineDesc descriptor, CompileOptions options) const {
    if (options.diagnostics) *options.diagnostics = {};
    // Check source contracts before specialization can remove any stage operation.
    auto vs = compiler::describe_entry(vertex.source(), &vertex.entry_layout());
    if (!vs) return std::unexpected(vs.error());
    auto fs = compiler::describe_entry(fragment.source(), &fragment.entry_layout());
    if (!fs) return std::unexpected(fs.error());
    if (auto valid = compiler::validate_graphics_pipeline(vs->signature, fs->signature, layout); !valid)
        return std::unexpected(valid.error());
    CompilationDiagnostics vd, fd;
    auto stage_options = options;
    stage_options.diagnostics = options.diagnostics ? &vd : nullptr;
    auto v = runes::detail::prepare_entry(*_impl->device(), vertex.source(), &vertex.entry_layout(),
        vertex.captures(), vertex.parameter_count(), stage_options, vertex.recording().diagnostics);
    if (options.diagnostics) options.diagnostics->vertex_preparation = std::move(vd.preparation);
    if (!v) return std::unexpected(v.error());
    stage_options.diagnostics = options.diagnostics ? &fd : nullptr;
    auto f = runes::detail::prepare_entry(*_impl->device(), fragment.source(), &fragment.entry_layout(),
        fragment.captures(), fragment.parameter_count(), stage_options, fragment.recording().diagnostics);
    if (options.diagnostics) options.diagnostics->fragment_preparation = std::move(fd.preparation);
    if (!f) return std::unexpected(f.error());
    const auto begin = std::chrono::steady_clock::now();
    auto result = _impl->compile({v->prepared, f->prepared, std::move(layout), descriptor, options});
    if (options.diagnostics) options.diagnostics->backend_lowering_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return result;
}
std::uint64_t pipeline_cache_key(const RasterCompileRequest &request) {
    std::uint64_t hash = 0xcbf29ce484222325ull;
    const auto mix = [&](std::uint64_t value) {
        for (unsigned i = 0; i < 8; ++i) { hash ^= (value >> (i * 8)) & 255u; hash *= 0x100000001b3ull; }
    };
    mix(ir::preparation_cache_hash(*request.vertex->function, request.options.optimize_ir,
                                 request.options.fast_math, request.vertex->preparation_identity));
    mix(ir::preparation_cache_hash(*request.fragment->function, request.options.optimize_ir,
                                 request.options.fast_math, request.fragment->preparation_identity));
    mix(request.options.spirv_immutable_locals);
    mix(request.layout.stride());
    mix(request.layout.attributes().size());
    for (const auto &attribute : request.layout.attributes()) {
        mix(attribute.location); mix(attribute.offset);
        mix(static_cast<unsigned>(attribute.type.scalar)); mix(attribute.type.lanes); mix(attribute.type.columns);
    }
    mix(static_cast<unsigned>(request.descriptor.cull));
    mix(static_cast<unsigned>(request.descriptor.front_face));
    mix(request.descriptor.blend.enabled); mix(request.descriptor.depth.enabled);
    mix(request.descriptor.depth.write_enabled); mix(static_cast<unsigned>(request.descriptor.depth.compare));
    return hash;
}
} // namespace runes::graphics
