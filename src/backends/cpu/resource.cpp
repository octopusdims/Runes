#include "resource.hpp"
#include "../texture_sampling.hpp"
#include "compiler.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace runes::cpu::detail {
void sample_level(Invocation *call, unsigned texture, unsigned sampler, float input_u, float input_v, float lod,
                  float *result) noexcept {
    if (!std::isfinite(input_u) || !std::isfinite(input_v) || !std::isfinite(lod)) {
        *call->status = 2;
        return;
    }
    const auto flags = call->strides[sampler];
    runes::detail::sample_rgba(static_cast<const std::byte *>(call->buffers[texture]),
                               static_cast<unsigned>(call->counts[texture]), static_cast<unsigned>(call->strides[texture]),
                               call->mip_counts ? call->mip_counts[texture] : 1u,
                               input_u, input_v, lod, flags & 1u, flags & 2u,
                               call->counts[sampler] != 0, flags & 4u, result);
}
std::span<std::byte> storage(rhi::BufferState &state) {
    auto *buffer = dynamic_cast<Buffer *>(&state);
    if (!buffer) throw std::invalid_argument("resource is not a CPU buffer");
    return buffer->bytes;
}
std::span<std::byte> storage(rhi::TextureState &state) {
    auto *texture = dynamic_cast<Texture *>(&state);
    if (!texture) throw std::invalid_argument("resource is not a CPU texture");
    return texture->bytes;
}

} // namespace runes::cpu::detail
