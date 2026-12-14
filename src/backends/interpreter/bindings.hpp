#pragma once

#include <runes/runtime/rhi/resource.hpp>
#include <optional>

namespace runes::interpreter::detail {

// Borrowed only while the runtime command retains the owning resources.
struct BufferView {
    std::span<std::byte> storage;
    std::size_t element_size;
    std::size_t count;
    std::mutex *mutex;
};
struct TextureView {
    std::span<std::byte> storage;
    std::uint32_t width, height, mip_count;
    std::mutex *mutex;
};
struct SamplerView {
    rhi::Filter filter, mip_filter;
    rhi::AddressMode address_u, address_v;
};
struct BindingView {
    std::span<const std::byte> value;
    std::optional<BufferView> buffer;
    std::optional<TextureView> texture;
    std::vector<TextureView> table;
    std::optional<SamplerView> sampler;
};

} // namespace runes::interpreter::detail
