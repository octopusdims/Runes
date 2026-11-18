#include <runes/runtime/cooperative_matmul.hpp>
#include <runes/runtime/rhi/cooperative_matmul.hpp>
#include <runes/runtime/device.hpp>
#include <limits>
#include <stdexcept>

namespace runes {
namespace {
Error invalid(std::string message) { return {.code = ErrorCode::invalid_binding, .message = std::move(message)}; }
} // namespace
const CooperativeMatmulDesc &CooperativeMatmulPipeline::descriptor() const {
    if (!_impl) throw std::logic_error("invalid cooperative-matmul pipeline");
    return _impl->descriptor;
}
const CooperativeMatmulSelection &CooperativeMatmulPipeline::selection() const {
    if (!_impl) throw std::logic_error("invalid cooperative-matmul pipeline");
    return _impl->selection;
}
const std::string &CooperativeMatmulPipeline::generated_source() const {
    if (!_impl) throw std::logic_error("invalid cooperative-matmul pipeline");
    return _impl->generated_source;
}
std::expected<void, Error> CooperativeMatmulPipeline::encode(CommandEncoder &encoder, const Buffer<std::uint32_t> &a,
                                                             const Buffer<std::uint32_t> &b,
                                                             const Buffer<float> &out) const {
    if (!_impl) return std::unexpected(invalid("invalid cooperative-matmul pipeline"));
    if (auto valid = rhi::validate_cooperative_matmul_buffers(_impl->descriptor, _impl->device_id, a.state(), b.state(),
                                                              out.state());
        !valid)
        return valid;
    auto command = _impl->command(a.state(), b.state(), out.state());
    if (!command) return std::unexpected(command.error());
    return encoder.append_extension(std::move(*command));
}
std::expected<void, Error> rhi::validate_cooperative_matmul_buffers(CooperativeMatmulDesc d, DeviceId device,
                                                                    const std::shared_ptr<BufferState> &a,
                                                                    const std::shared_ptr<BufferState> &b,
                                                                    const std::shared_ptr<BufferState> &out) {
    if (!a || !b || !out) return std::unexpected(invalid("invalid matrix buffer"));
    if (a->device_id != device || b->device_id != device || out->device_id != device)
        return std::unexpected(invalid("cooperative-matmul buffers belong to another device"));
    if (a == out || b == out) return std::unexpected(invalid("cooperative-matmul output aliases input storage"));
    if (a->type != runes::type_of<std::uint32_t>() || b->type != runes::type_of<std::uint32_t>() ||
        out->type != runes::type_of<float>() || a->element_size != 4 || b->element_size != 4 || out->element_size != 4)
        return std::unexpected(invalid("cooperative-matmul requires packed u32 inputs and f32 output storage"));
    if (a->count < (std::uint64_t(d.m) * d.k + 1) / 2 || b->count < (std::uint64_t(d.k) * d.n + 1) / 2 ||
        out->count < std::uint64_t(d.m) * d.n)
        return std::unexpected(invalid("cooperative-matmul buffer is too small"));
    return {};
}
std::expected<CooperativeMatmulPipeline, Error> prepare_cooperative_matmul(const Device &device,
                                                                           CooperativeMatmulDesc d) {
    if (!device.valid()) return std::unexpected(invalid("cooperative matmul requires a valid device"));
    if (!d.m || !d.n || !d.k || std::uint64_t(d.m) * d.k > std::numeric_limits<std::uint32_t>::max() ||
        std::uint64_t(d.k) * d.n > std::numeric_limits<std::uint32_t>::max() ||
        std::uint64_t(d.m) * d.n > std::numeric_limits<std::uint32_t>::max())
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "native matrix dimensions require positive u32-indexed tensors"});
    auto extension = device.implementation()->extension(rhi::CooperativeMatmulDeviceImpl::extension_name);
    if (!extension) return std::unexpected(extension.error());
    auto typed = std::dynamic_pointer_cast<rhi::CooperativeMatmulDeviceImpl>(*extension);
    if (!typed)
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "cooperative-matmul extension has an incompatible type"});
    auto pipeline = typed->prepare(d);
    if (!pipeline) return std::unexpected(pipeline.error());
    return CooperativeMatmulPipeline{std::move(*pipeline)};
}
} // namespace runes
