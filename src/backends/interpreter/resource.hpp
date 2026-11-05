#pragma once

#include <runes/runtime/rhi/resource.hpp>
#include "bindings.hpp"

namespace runes::interpreter::internal {

class CpuBuffer final : public rhi::BufferState {
    std::vector<std::byte> _bytes;
public:
    explicit CpuBuffer(std::size_t size) : _bytes(size) {}
    std::span<std::byte> bytes() noexcept { return _bytes; }
};

class CpuTexture final : public rhi::TextureState {
    std::vector<std::byte> _bytes;
public:
    explicit CpuTexture(std::size_t size) : _bytes(size) {}
    std::span<std::byte> bytes() noexcept { return _bytes; }
};

[[nodiscard]] std::expected<std::span<std::byte>, Error> storage(rhi::BufferState &resource);
[[nodiscard]] std::expected<std::span<std::byte>, Error> storage(rhi::TextureState &resource);
[[nodiscard]] std::expected<std::vector<BindingView>, Error>
resolve_bindings(const std::vector<rhi::ResourceBinding> &bindings);

} // namespace runes::interpreter::internal
