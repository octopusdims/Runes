#include "metal_compiler.hpp"
#include <runes/codegen/msl.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
#include <runes/compute/features.hpp>
#include <algorithm>

namespace runes::metal {

std::expected<std::shared_ptr<detail::PipelineImpl>, Error>
MetalCompiler::compile(std::shared_ptr<detail::DeviceImpl> owner, id<MTLDevice> device,
                       std::shared_ptr<const ir::Function> function, CompileOptions options) {
    @autoreleasepool {
        const auto validate_threadgroup = [&](id<MTLComputePipelineState> state) -> std::expected<void, Error> {
            if (options.initial_threadgroup.volume() > state.maxTotalThreadsPerThreadgroup) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                    .message = "initial threadgroup exceeds the Metal pipeline thread limit"});
            }
            return {};
        };
        const auto uses_ray_queries = std::any_of(function->parameters.begin(), function->parameters.end(),
            [](const auto &parameter) { return parameter.kind == ir::ParameterKind::acceleration_structure; });
        if (uses_ray_queries && !owner->capabilities().ray_tracing) {
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                .message = "Metal ray queries require the ray tracing backend, macOS 12 and a supported device"});
        }
        auto key = ir::preparation_cache_hash(*function, options.optimize_ir, options.fast_math);
        if (options.diagnostics) options.diagnostics->backend_cache_lookup = true;
        {
            std::scoped_lock lock{_cache_mutex};
            if (const auto found = _cache.find(key); found != _cache.end()) {
                if (auto cached = found->second.lock()) {
                    if (options.diagnostics) options.diagnostics->backend_cache_hit = true;
                    if (auto result = validate_threadgroup(cached->state); !result)
                        return std::unexpected(result.error());
                    return cached;
                }
            }
        }

        auto artifact = codegen::compile_msl(*function);
        if (!artifact) {
            return std::unexpected(artifact.error());
        }
        if (artifact->uses_float_atomic_add) {
            auto queried = owner->extension(detail::ComputeFeaturesExtension::extension_name);
            if (!queried) return std::unexpected(queried.error());
            const auto features = std::dynamic_pointer_cast<detail::ComputeFeaturesExtension>(*queried);
            if (!features) return std::unexpected(Error{.code = ErrorCode::invalid_program,
                .message = "compute feature extension has an incompatible type"});
            const auto &feature = features->features.atomics.buffer_f32_add;
            if (!feature.known || !feature.supported || !feature.enabled || !feature.lowered)
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                    .message = "Metal buffer FP32 atomic add requires macOS 13/MSL 3.0 and verified Apple7-family support"});
        }
        if (artifact->bindings.uses_argument_buffer &&
            device.argumentBuffersSupport != MTLArgumentBuffersTier2) {
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                .message = "compute resources exceed direct Metal bindings and require Tier 2 argument buffers"});
        }
        auto *source = &artifact->source;
        NSString *source_string = [[NSString alloc] initWithBytes:source->data()
                                                           length:source->size()
                                                         encoding:NSUTF8StringEncoding];
        NSError *library_error = nil;
        auto compile_options = [[MTLCompileOptions alloc] init];
        if (uses_ray_queries) {
            if (@available(macOS 12.0, *)) { compile_options.languageVersion = MTLLanguageVersion2_4; }
        }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 130000
        if (artifact->uses_float_atomic_add) {
            if (@available(macOS 13.0, *)) compile_options.languageVersion = MTLLanguageVersion3_0;
        }
#endif
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            compile_options.mathMode = options.fast_math ? MTLMathModeFast : MTLMathModeSafe;
        } else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            compile_options.fastMathEnabled = options.fast_math;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> library = [device newLibraryWithSource:source_string
                                                      options:compile_options
                                                        error:&library_error];
        if (library == nil) {
            return std::unexpected(Error{
                .code = ErrorCode::compilation_failed,
                .message =
                    "Metal failed to compile generated MSL: " + from_ns(library_error.localizedDescription),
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
                .message = "Metal failed to create compute pipeline: " +
                           from_ns(pipeline_error.localizedDescription),
                .generated_source = *source,
            });
        }
        if (auto result = validate_threadgroup(state); !result)
            return std::unexpected(result.error());

        auto pipeline = std::make_shared<MetalPipeline>();
        pipeline->owner = owner;
        pipeline->device_id = owner->device_id();
        pipeline->backend = detail::BackendKind::metal;
        pipeline->binding_layout = std::move(artifact->bindings);
        pipeline->function = std::move(function);
        pipeline->generated_source = std::move(*source);
        pipeline->library = library;
        if (pipeline->binding_layout.uses_argument_buffer) {
            pipeline->argument_function = metal_function;
        }
        pipeline->state = state;
        {
            std::scoped_lock lock{_cache_mutex};
            _cache[key] = pipeline;
        }
        return pipeline;
    }
}

} // namespace runes::metal
