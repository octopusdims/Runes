#include "metal_device.hpp"
#include "metal_resource.hpp"
#include <runes/runtime/detail/cooperative_matmul.hpp>
#include <runes/runtime/compute_features.hpp>
#include <runes/runtime/device.hpp>
#include <sstream>

namespace runes::metal {
namespace {
Error matrix_error(std::string message, ErrorCode code = ErrorCode::unsupported) {
    return {.code = code, .message = std::move(message)};
}
class MatrixPipeline;
class MatrixCommand final : public detail::ExtensionCommand {
  public:
    std::shared_ptr<MatrixPipeline> pipeline;
    std::shared_ptr<MetalBuffer> a, b, output;
    std::vector<detail::ResourceUsage> resource_usages() const override {
        return {{a, ir::Access::read, detail::PipelineStage::compute},
                {b, ir::Access::read, detail::PipelineStage::compute},
                {output, ir::Access::write, detail::PipelineStage::compute}};
    }
    std::expected<void, Error> validate(DeviceId device) const override;
    std::expected<void, Error> encode(const detail::NativeCommandContext &context) const override;
};
class MatrixPipeline final : public detail::CooperativeMatmulImpl, public std::enable_shared_from_this<MatrixPipeline> {
  public:
    std::shared_ptr<detail::DeviceImpl> owner;
    __strong id<MTLComputePipelineState> state;
    std::expected<std::shared_ptr<detail::ExtensionCommand>, Error>
    command(std::shared_ptr<detail::BufferState> a, std::shared_ptr<detail::BufferState> b,
            std::shared_ptr<detail::BufferState> out) override {
        auto result = std::make_shared<MatrixCommand>();
        result->pipeline = shared_from_this();
        result->a = std::dynamic_pointer_cast<MetalBuffer>(a);
        result->b = std::dynamic_pointer_cast<MetalBuffer>(b);
        result->output = std::dynamic_pointer_cast<MetalBuffer>(out);
        if (auto valid = result->validate(device_id); !valid) return std::unexpected(valid.error());
        return result;
    }
};
std::expected<void, Error> MatrixCommand::validate(DeviceId device) const {
    if (!pipeline || device != pipeline->device_id || !a || !b || !output || !a->handle || !b->handle ||
        !output->handle)
        return std::unexpected(matrix_error("invalid Metal matrix command", ErrorCode::invalid_binding));
    return detail::validate_cooperative_matmul_buffers(pipeline->descriptor, device, a, b, output);
}
std::expected<void, Error> MatrixCommand::encode(const detail::NativeCommandContext &context) const {
    if (context.backend != detail::BackendKind::metal || !context.command_buffer)
        return std::unexpected(matrix_error("native matrix command requires Metal"));
    if (auto valid = validate(context.device_id); !valid) return valid;
    const auto command_buffer = (__bridge id<MTLCommandBuffer>)context.command_buffer;
    auto encoder = [command_buffer computeCommandEncoder];
    if (!encoder)
        return std::unexpected(matrix_error("Metal matrix encoder creation failed", ErrorCode::execution_failed));
    for (auto fence : context.wait_fences) [encoder waitForFence:(__bridge id<MTLFence>)fence];
    [encoder setComputePipelineState:pipeline->state];
    [encoder setBuffer:a->handle offset:0 atIndex:0];
    [encoder setBuffer:b->handle offset:0 atIndex:1];
    [encoder setBuffer:output->handle offset:0 atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(pipeline->descriptor.n / pipeline->selection.tile_n,
                                              pipeline->descriptor.m / pipeline->selection.tile_m, 1)
            threadsPerThreadgroup:MTLSizeMake(pipeline->selection.subgroup_size, 1, 1)];
    if (context.signal_fence) [encoder updateFence:(__bridge id<MTLFence>)context.signal_fence];
    [encoder endEncoding];
    return {};
}

class MatrixDevice final : public detail::CooperativeMatmulDeviceImpl {
    std::shared_ptr<detail::DeviceImpl> _owner;

  public:
    explicit MatrixDevice(std::shared_ptr<detail::DeviceImpl> owner) : _owner{std::move(owner)} {}
    std::expected<std::shared_ptr<detail::CooperativeMatmulImpl>, Error> prepare(CooperativeMatmulDesc d) override {
        @autoreleasepool {
            if (d.m % 8 || d.n % 8 || d.k % 8)
                return std::unexpected(matrix_error("Metal FP16 matrix path requires complete 8x8x8 tiles"));
            auto features = query_compute_features(Device{_owner});
            if (!features) return std::unexpected(features.error());
            if (!features->cooperative_matrix.multiply_add.enabled)
                return std::unexpected(matrix_error("Metal device does not support SIMD-group matrix multiply"));
            auto result = std::make_shared<MatrixPipeline>();
            result->owner = _owner;
            result->device_id = _owner->device_id();
            result->descriptor = d;
            const bool tensor = features->cooperative_matrix.tensor_multiply_add.enabled && d.m % 16 == 0 &&
                                d.n % 16 == 0 && d.k % 16 == 0;
            std::ostringstream source;
            if (tensor) {
                source << "#include <metal_stdlib>\n"
                          "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                          "using namespace metal;\nusing namespace mpp::tensor_ops;\n"
                          // MPP's tensor trait does not accept const-qualified element
                          // types. These pointers are only read; hazards remain read-only.
                          "kernel void runes_cooperative_matmul(device half* a [[buffer(0)]], "
                          "device half* b [[buffer(1)]], device float* output [[buffer(2)]], "
                          "uint3 tile [[threadgroup_position_in_grid]]) {\n"
                          "  auto av = tensor(a, dextents<int,2>{16,16}, array<int,2>{1,"
                       << d.k
                       << "});\n"
                          "  auto bv = tensor(b, dextents<int,2>{16,16}, array<int,2>{1,"
                       << d.n
                       << "});\n"
                          "  constexpr auto desc = matmul2d_descriptor(16,16,16,false,false,false, "
                          "matmul2d_descriptor::mode::multiply_accumulate);\n"
                          "  matmul2d<desc, execution_simdgroup> op;\n"
                          "  auto acc = op.get_destination_cooperative_tensor<decltype(av),decltype(bv),float>();\n"
                          "  #pragma unroll\n"
                          "  for (uint i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;\n"
                          "  for (uint k = 0; k < "
                       << d.k
                       << "u; k += 16u) {\n"
                          "    auto ak = tensor(a + tile.y * 16u * "
                       << d.k
                       << "u + k, "
                          "dextents<int,2>{16,16}, array<int,2>{1,"
                       << d.k
                       << "});\n"
                          "    auto bk = tensor(b + k * "
                       << d.n
                       << "u + tile.x * 16u, "
                          "dextents<int,2>{16,16}, array<int,2>{1,"
                       << d.n
                       << "});\n"
                          "    op.run(ak, bk, acc);\n"
                          "  }\n"
                          "  auto destination = tensor(output + tile.y * 16u * "
                       << d.n
                       << "u + tile.x * 16u, "
                          "dextents<int,2>{16,16}, array<int,2>{1,"
                       << d.n
                       << "});\n"
                          "  acc.store(destination);\n}\n";
            } else
                source << "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
                          "kernel void runes_cooperative_matmul(device const half* a [[buffer(0)]], "
                          "device const half* b [[buffer(1)]], device float* output [[buffer(2)]], "
                          "uint3 tile [[threadgroup_position_in_grid]]) {\n"
                          "  auto acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
                          "  for (uint k = 0; k < "
                       << d.k
                       << "u; k += 8u) {\n"
                          "    simdgroup_half8x8 av, bv;\n"
                          "    simdgroup_load(av, a + tile.y * 8u * "
                       << d.k << "u + k, " << d.k
                       << "u);\n"
                          "    simdgroup_load(bv, b + k * "
                       << d.n << "u + tile.x * 8u, " << d.n
                       << "u);\n"
                          "    simdgroup_multiply_accumulate(acc, av, bv, acc);\n"
                          "  }\n"
                          "  simdgroup_store(acc, output + tile.y * 8u * "
                       << d.n << "u + tile.x * 8u, " << d.n << "u);\n}\n";
            result->generated_source = source.str();
            const auto native = (__bridge id<MTLDevice>)_owner->native_handle();
            auto options = [[MTLCompileOptions alloc] init];
            options.languageVersion = MTLLanguageVersion2_3;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (@available(macOS 26.0, *)) {
                if (tensor) options.languageVersion = MTLLanguageVersion4_0;
            }
#endif
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0, *))
                options.mathMode = MTLMathModeSafe;
            else
#endif
            {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                options.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            NSError *error = nil;
            auto library = [native newLibraryWithSource:[NSString stringWithUTF8String:result->generated_source.c_str()]
                                                options:options
                                                  error:&error];
            if (!library)
                return std::unexpected(
                    matrix_error("Metal matrix compilation failed: " + from_ns(error.localizedDescription),
                                 ErrorCode::compilation_failed));
            auto function = [library newFunctionWithName:@"runes_cooperative_matmul"];
            result->state = [native newComputePipelineStateWithFunction:function error:&error];
            if (!result->state)
                return std::unexpected(
                    matrix_error("Metal matrix pipeline failed: " + from_ns(error.localizedDescription),
                                 ErrorCode::compilation_failed));
            const auto width = result->state.threadExecutionWidth;
            if (!width || width > result->state.maxTotalThreadsPerThreadgroup)
                return std::unexpected(matrix_error("Metal matrix pipeline has no valid full SIMD group"));
            const auto tile = tensor ? 16u : 8u;
            result->selection = {.backend = tensor ? CooperativeMatmulBackend::metal_tensor
                                                   : CooperativeMatmulBackend::metal_simdgroup,
                                 .tile_m = tile,
                                 .tile_n = tile,
                                 .tile_k = tile,
                                 .subgroup_size = std::uint32_t(width)};
            return result;
        }
    }
};
} // namespace

std::expected<std::shared_ptr<detail::DeviceExtension>, Error>
create_cooperative_matmul_extension(const std::shared_ptr<detail::DeviceImpl> &owner) {
    return std::make_shared<MatrixDevice>(owner);
}
} // namespace runes::metal
