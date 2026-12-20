#include <runes/compiler.hpp>
#include "metal_compiler.hpp"
#include "metal_compile_options.hpp"
#include "metal_device.hpp"
#include <runes/codegen/msl.hpp>
#include <runes/ir/passes/pipeline.hpp>
#include <runes/runtime/diagnostics.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
#include <runes/runtime/rhi/compute_features.hpp>
#include <algorithm>

namespace runes::metal::detail {

std::expected<std::shared_ptr<rhi::PipelineImpl>, Error>
MetalCompiler::compile(std::shared_ptr<rhi::DeviceImpl> owner, id<MTLDevice> device,
                       const rhi::ComputeCompileRequest &request, bool force_argument_buffer) {
    const auto &function = request.prepared->function;
    const auto &options = request.options;
    if (auto valid = validate_texture_tables(*function, owner->capabilities().texture_tables); !valid)
        return std::unexpected(valid.error());
    @autoreleasepool {
        const auto validate_threadgroup = [&](id<MTLComputePipelineState> state) -> std::expected<void, Error> {
            if (function->effective_block_size().volume() > state.maxTotalThreadsPerThreadgroup) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                             .message = "kernel block size exceeds the Metal pipeline thread limit"});
            }
            return {};
        };
        const auto uses_ray_queries =
            std::any_of(function->parameters.begin(), function->parameters.end(), [](const auto &parameter) {
                return parameter.kind == runes::ParameterKind::acceleration_structure;
            });
        if (uses_ray_queries && !owner->capabilities().ray_tracing) {
            return std::unexpected(
                Error{.code = ErrorCode::unsupported,
                      .message = "Metal ray queries require the ray tracing backend, macOS 12 and a supported device"});
        }
        const auto key = std::pair{
            ir::preparation_cache_hash(*function, options.optimize_ir, options.fast_math, request.prepared->preparation_identity),
            force_argument_buffer};
        auto make_pipeline = [&] {
            auto pipeline = std::make_shared<MetalPipeline>(request);
            pipeline->owner = owner;
            pipeline->device_id = owner->device_id();
            pipeline->backend = rhi::BackendKind::metal;
            pipeline->compile_options = options;
            pipeline->compile_options.diagnostics = nullptr;
            return pipeline;
        };
        if (options.diagnostics) options.diagnostics->backend_cache_lookup = true;
        {
            std::scoped_lock lock{_cache_mutex};
            if (const auto found = _cache.find(key); found != _cache.end()) {
                if (auto cached = found->second.lock()) {
                    if (options.diagnostics) {
                        options.diagnostics->backend_cache_hit = true;
                        options.diagnostics->artifact_bytes = cached->generated_source.size();
                    }
                    if (auto result = validate_threadgroup(cached->state); !result)
                        return std::unexpected(result.error());
                    return cached;
                }
            }
            if (const auto *saved = _recent.find(key)) {
                if (auto result = validate_threadgroup(saved->program.state); !result)
                    return std::unexpected(result.error());
                auto pipeline = make_pipeline();
                static_cast<MetalProgram &>(*pipeline) = saved->program;
                pipeline->generated_source = saved->source;
                pipeline->native_tile_matmul = saved->native_tile_matmul;
                if (options.diagnostics) {
                    options.diagnostics->backend_cache_hit = true;
                    options.diagnostics->artifact_bytes = saved->source.size();
                }
                _cache[key] = pipeline;
                return pipeline;
            }
        }

        bool native_tile_matmul = false;
        if (!function->tile_dots.empty()) {
            auto queried = owner->extension(rhi::ComputeFeaturesExtension::extension_name);
            if (queried) {
                const auto features = std::dynamic_pointer_cast<rhi::ComputeFeaturesExtension>(*queried);
                native_tile_matmul = features && features->features.cooperative_matrix.multiply_add.enabled &&
                                     features->features.cooperative_matrix.compute_stage;
            }
        }
        auto artifact = codegen::compile_msl(
            *function, {.force_argument_buffer = force_argument_buffer,
                        .native_tile_matmul = native_tile_matmul,
                        .threadgroup_size = function->effective_block_size().x,
                        .max_shared_bytes = static_cast<std::size_t>(device.maxThreadgroupMemoryLength),
                        .fast_math = options.fast_math});
        if (!artifact) {
            return std::unexpected(artifact.error());
        }
        if (artifact->uses_float_atomic_add) {
            auto queried = owner->extension(rhi::ComputeFeaturesExtension::extension_name);
            if (!queried) return std::unexpected(queried.error());
            const auto features = std::dynamic_pointer_cast<rhi::ComputeFeaturesExtension>(*queried);
            if (!features)
                return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                             .message = "compute feature extension has an incompatible type"});
            const auto &feature = features->features.atomics.buffer_f32_add;
            if (!feature.known || !feature.supported || !feature.enabled || !feature.lowered)
                return std::unexpected(Error{
                    .code = ErrorCode::unsupported,
                    .message =
                        "Metal buffer FP32 atomic add requires macOS 13/MSL 3.0 and verified Apple7-family support"});
        }
        if (artifact->bindings.uses_argument_buffer && device.argumentBuffersSupport != MTLArgumentBuffersTier2) {
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "Metal compute argument buffers require Tier 2 support"});
        }
        if (options.diagnostics) options.diagnostics->artifact_bytes = artifact->source.size();
        auto *source = &artifact->source;
        NSString *source_string = [[NSString alloc] initWithBytes:source->data()
                                                           length:source->size()
                                                         encoding:NSUTF8StringEncoding];
        NSError *library_error = nil;
        auto compile_options = [[MTLCompileOptions alloc] init];
        const bool grouped_ray_queries = uses_ray_queries && device.argumentBuffersSupport == MTLArgumentBuffersTier2;
        if (grouped_ray_queries)
            compile_options.preprocessorMacros = @{@"RUNES_GROUPED_RAY_QUERIES" : @1};
        if (artifact->uses_tile_matmul) {
            if (@available(macOS 11.0, *)) compile_options.languageVersion = MTLLanguageVersion2_3;
        }
        if (uses_ray_queries) {
            if (@available(macOS 12.0, *)) {
                compile_options.languageVersion = MTLLanguageVersion2_4;
            }
        }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 130000
        if (artifact->uses_float_atomic_add) {
            if (@available(macOS 13.0, *)) compile_options.languageVersion = MTLLanguageVersion3_0;
        }
#endif
        // A ray-query pipeline can receive either triangles or native curves.
        // Keep legacy triangle queries on MSL 2.4 on older systems; curve_data
        // requires MSL 3.1. This does not change ordinary compute requirements.
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (uses_ray_queries) {
            if (@available(macOS 14.0, *)) compile_options.languageVersion = MTLLanguageVersion3_1;
        }
#endif
        configure_math_options(compile_options, options.fast_math);
        id<MTLLibrary> library = [device newLibraryWithSource:source_string
                                                      options:compile_options
                                                        error:&library_error];
        if (library == nil) {
            return std::unexpected(Error{
                .code = ErrorCode::compilation_failed,
                .message = "Metal failed to compile generated MSL: " + from_ns(library_error.localizedDescription),
                .generated_source = *source,
            });
        }

        NSString *function_name = [NSString stringWithUTF8String:function->name.c_str()];
        id<MTLFunction> metal_function = [library newFunctionWithName:function_name];
        if (metal_function == nil) {
            return std::unexpected(Error{
                .code = ErrorCode::compilation_failed,
                .message = "generated Metal library does not contain " + function->name,
                .generated_source = *source,
            });
        }
        NSError *pipeline_error = nil;
        id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:metal_function
                                                                                  error:&pipeline_error];
        if (state == nil) {
            return std::unexpected(Error{
                .code = ErrorCode::compilation_failed,
                .message = "Metal failed to create compute pipeline: " + from_ns(pipeline_error.localizedDescription),
                .generated_source = *source,
            });
        }
        if (auto result = validate_threadgroup(state); !result) return std::unexpected(result.error());
        // SIMD width is a pipeline property. A native dot is only selected
        // after the emitted pipeline confirms the width used by its layout.
        if (artifact->uses_tile_matmul && state.threadExecutionWidth != 32) {
            auto portable = codegen::compile_msl(
                *function, {.force_argument_buffer = force_argument_buffer, .fast_math = options.fast_math});
            if (!portable) return std::unexpected(portable.error());
            source_string = [NSString stringWithUTF8String:portable->source.c_str()];
            library = [device newLibraryWithSource:source_string options:compile_options error:&library_error];
            if (!library)
                return std::unexpected(Error{.code = ErrorCode::compilation_failed,
                                             .message = "Metal portable tile compilation failed: " +
                                                        from_ns(library_error.localizedDescription),
                                             .generated_source = portable->source});
            metal_function = [library newFunctionWithName:function_name];
            state = [device newComputePipelineStateWithFunction:metal_function error:&pipeline_error];
            if (!state)
                return std::unexpected(Error{.code = ErrorCode::compilation_failed,
                                             .message = "Metal portable tile pipeline failed: " +
                                                        from_ns(pipeline_error.localizedDescription),
                                             .generated_source = portable->source});
            if (auto result = validate_threadgroup(state); !result) return std::unexpected(result.error());
            artifact = std::move(portable);
            source = &artifact->source;
        }

        auto pipeline = make_pipeline();
        pipeline->binding_layout = std::move(artifact->bindings);
        pipeline->grouped_ray_queries = grouped_ray_queries;
        pipeline->generated_source = std::move(*source);
        pipeline->native_tile_matmul = artifact->uses_tile_matmul;
        pipeline->library = library;
        if (pipeline->binding_layout.uses_argument_buffer) {
            pipeline->argument_function = metal_function;
        }
        pipeline->state = state;
        for (std::uint32_t i = 0; i < function->parameters.size(); ++i) {
            const auto &param = function->parameters[i];
            if ((param.kind == ParameterKind::buffer && !pipeline->binding_layout.uses_argument_buffer) ||
                (param.kind == ParameterKind::texture && !param.texture_count))
                pipeline->alias_candidates.push_back(i);
        }
        {
            std::scoped_lock lock{_cache_mutex};
            _cache[key] = pipeline;
            _recent.insert(key, {*pipeline, pipeline->generated_source, pipeline->native_tile_matmul});
        }
        return pipeline;
    }
}

std::expected<std::shared_ptr<MetalPipeline>, Error>
specialize_aliases(std::shared_ptr<MetalPipeline> pipeline, std::span<const rhi::ResourceBinding> bindings) {
    const auto &parameters = pipeline->function->parameters;
    if (bindings.size() != parameters.size())
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "Metal alias bindings do not match the pipeline"});
    const auto same_resource = [&](std::size_t i, std::size_t j) {
        if (parameters[i].kind != parameters[j].kind) return false;
        // Tables have no scalar native texture. Shared validation checks their children.
        if (parameters[i].texture_count || parameters[j].texture_count) return false;
        if (parameters[i].kind == runes::ParameterKind::buffer)
            return native_buffer(*bindings[i].buffer) == native_buffer(*bindings[j].buffer);
        if (parameters[i].kind == runes::ParameterKind::texture)
            return bindings[i].texture->native_handle() == bindings[j].texture->native_handle();
        return false;
    };
    bool buffer_alias = false;
    bool texture_alias = false;
    const auto &indices = pipeline->alias_candidates;
    for (std::size_t a = 1; a < indices.size(); ++a) {
        const auto i = indices[a];
        for (std::size_t b = 0; b < a; ++b) {
            const auto j = indices[b];
            const bool buffer = parameters[i].kind == runes::ParameterKind::buffer;
            if (!buffer && parameters[i].access == parameters[j].access) continue;
            if (!same_resource(i, j)) continue;
            buffer_alias |= buffer;
            texture_alias |= !buffer;
        }
    }
    if (!buffer_alias && !texture_alias) return pipeline;

    // Key by the equality pattern, never by resource addresses: the same
    // variant can be rebound safely to other allocations and used by streams.
    std::vector<std::uint32_t> groups(parameters.size());
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        groups[i] = static_cast<std::uint32_t>(i);
        for (std::size_t j = 0; j < i; ++j) {
            if (!same_resource(i, j)) continue;
            groups[i] = groups[j];
            break;
        }
    }
    std::scoped_lock lock{pipeline->alias_mutex};
    if (const auto found = pipeline->alias_variants.find(groups); found != pipeline->alias_variants.end())
        return found->second;
    auto function = std::make_shared<ir::Function>(*pipeline->function);
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (parameters[i].kind == runes::ParameterKind::texture) {
            auto &access = function->parameters[groups[i]].access;
            if (access != parameters[i].access) access = runes::ResourceAccess::read_write;
        }
    }
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (parameters[i].kind == runes::ParameterKind::texture)
            function->parameters[i].access = function->parameters[groups[i]].access;
    }
    auto device = std::dynamic_pointer_cast<MetalDevice>(pipeline->owner);
    if (!device)
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "Metal alias specialization requires the owning Metal device"});
    auto prepared = std::make_shared<compiler::PreparedEntry>(*pipeline->prepared);
    prepared->function = std::move(function);
    const rhi::ComputeCompileRequest request{
        .prepared = std::move(prepared),
        .options = pipeline->compile_options,
        .immutable_bindings = pipeline->immutable_bindings};
    auto compiled = device->compile_alias_variant(request, pipeline->binding_layout.uses_argument_buffer || buffer_alias);
    if (!compiled) return std::unexpected(compiled.error());
    auto variant = std::static_pointer_cast<MetalPipeline>(*compiled);
    pipeline->alias_variants.emplace(std::move(groups), variant);
    return variant;
}

} // namespace runes::metal::detail
