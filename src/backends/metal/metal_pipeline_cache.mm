#include "metal_pipeline_cache.hpp"
#import <CommonCrypto/CommonDigest.h>
#include <chrono>
#include <cstdlib>

namespace runes::metal::detail {
namespace {

// Hash the emitted MSL (including alias and portable tile variants) and all
// compile settings that aren't part of the source. Never key on a pointer.
std::string archive_key(id<MTLDevice> device, id<MTLFunction> function, MTLCompileOptions *options,
                        std::string_view source, bool fast_math) {
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    const auto append = [&](std::string_view bytes) {
        const std::uint64_t size = bytes.size();
        CC_SHA256_Update(&hash, &size, sizeof(size));
        CC_SHA256_Update(&hash, bytes.data(), static_cast<CC_LONG>(size));
    };
    append("runes-metal-compute-v1");
    // Instrumented pipelines can have a different Metal function identity.
    // A validation run must never replace a production archive on a miss.
    if (const auto *validation = std::getenv("MTL_SHADER_VALIDATION"); validation && std::string_view(validation) == "1")
        append("shader-validation");
    append(NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
    append(device.name.UTF8String);
    append(std::to_string(device.registryID));
    append(std::to_string(options.languageVersion));
    append(fast_math ? "fast" : "precise");
    NSDictionary *macros = options.preprocessorMacros;
    for (NSString *name in [macros.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
        append(name.UTF8String);
        append([macros[name] description].UTF8String);
    }
    append(function.name.UTF8String);
    append(source);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &hash);
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    for (auto byte : digest) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

NSURL *file_url(const std::filesystem::path &path) {
    return [NSURL fileURLWithFileSystemRepresentation:path.c_str() isDirectory:NO relativeToURL:nil];
}

id<MTLComputePipelineState> archived_pipeline(id<MTLDevice> device, id<MTLFunction> function,
                                              runes::detail::ShaderDiskCache &cache, const std::filesystem::path &path,
                                              CompilationDiagnostics *diagnostics, NSError **error)
    API_AVAILABLE(macos(11.0)) {
    auto descriptor = [[MTLComputePipelineDescriptor alloc] init];
    descriptor.computeFunction = function;
    auto archive_options = [[MTLBinaryArchiveDescriptor alloc] init];
    if (diagnostics) diagnostics->pipeline_binary_cache_hit = false;
    if (cache.readable(path, 128u << 20)) {
        archive_options.url = file_url(path);
        auto archive = [device newBinaryArchiveWithDescriptor:archive_options error:nullptr];
        if (archive) {
            descriptor.binaryArchives = @[archive];
            // Loading a file alone is not a hit. Require the exact pipeline
            // to be present without silently recompiling on a driver miss.
            auto state = [device newComputePipelineStateWithDescriptor:descriptor
                                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                           reflection:nullptr error:nullptr];
            if (state) {
                if (diagnostics) diagnostics->pipeline_binary_cache_hit = true;
                cache.touch(path);
                return state;
            }
            descriptor.binaryArchives = @[];
        }
        archive_options.url = nil;
    }

    auto state = [device newComputePipelineStateWithFunction:function error:error];
    if (!state) return nil;
    cache.publish(path, [&](const auto &temporary) {
        auto archive = [device newBinaryArchiveWithDescriptor:archive_options error:nullptr];
        return archive && [archive addComputePipelineFunctionsWithDescriptor:descriptor error:nullptr] &&
               [archive serializeToURL:file_url(temporary) error:nullptr];
    });
    return state;
}

} // namespace

id<MTLComputePipelineState> compute_pipeline(id<MTLDevice> device, id<MTLFunction> function,
                                             MTLCompileOptions *options, std::string_view source, bool fast_math,
                                             runes::detail::ShaderDiskCache &cache,
                                             CompilationDiagnostics *diagnostics, NSError **error) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    id<MTLComputePipelineState> state = nil;
    if (@available(macOS 11.0, *)) {
        if (cache.enabled() && source.size() <= UINT32_MAX) {
            auto path = cache.entry(archive_key(device, function, options, source, fast_math));
            state = archived_pipeline(device, function, cache, path, diagnostics, error);
        } else {
            state = [device newComputePipelineStateWithFunction:function error:error];
        }
    } else {
        state = [device newComputePipelineStateWithFunction:function error:error];
    }
    if (diagnostics) {
        if (@available(macOS 15.0, *)) {
            if (state) diagnostics->metal_shader_validation = state.shaderValidation == MTLShaderValidationEnabled;
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start);
        diagnostics->native_pipeline_creation_ms = diagnostics->native_pipeline_creation_ms.value_or(0.) + elapsed.count();
    }
    return state;
}

} // namespace runes::metal::detail
