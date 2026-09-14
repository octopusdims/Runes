#pragma once

#include <runes/runtime/rhi/resource.hpp>

namespace runes::interpreter::internal {

class CpuBuffer final : public detail::BufferState {
    std::vector<std::byte> _bytes;
public:
    explicit CpuBuffer(std::size_t size) : _bytes(size) {}
    std::span<std::byte> host_bytes() noexcept override { return _bytes; }
};

class CpuTexture final : public detail::TextureState {
    std::vector<std::byte> _bytes;
public:
    explicit CpuTexture(std::size_t size) : _bytes(size) {}
    std::span<std::byte> host_bytes() noexcept override { return _bytes; }
};

} // namespace runes::interpreter::internal
