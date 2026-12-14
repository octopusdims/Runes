#pragma once

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <runes/ir.hpp>
#include <runes/core/resource_lease.hpp>
#include <runes/runtime/buffer_options.hpp>
#include <runes/runtime/rhi/device_info.hpp>

namespace runes {

class Device;
namespace rhi {

struct ResourceState : ResourceLifetime {
    std::shared_ptr<DeviceImpl> owner;
    DeviceId device_id{0};
    mutable std::mutex mutex;
    virtual ~ResourceState() = default;
    [[nodiscard]] virtual void *native_handle() const noexcept { return nullptr; }
};

struct BufferDesc {
    runes::Type type{};
    std::size_t element_size{0};
    std::size_t count{0};
    BufferUsage usage{BufferUsage::ordinary};
    BufferInitialization initialization{BufferInitialization::zero};
};

enum class TextureFormat : std::uint8_t { rgba32float, depth32float };

struct TextureDesc {
    std::uint32_t width{0};
    std::uint32_t height{0};
    TextureFormat format{TextureFormat::rgba32float};
    std::uint32_t mip_count{1};

    [[nodiscard]] std::size_t storage_bytes() const {
        const auto max_levels = width && height ? std::bit_width(std::max(width, height)) : 1u;
        if (!mip_count || mip_count > max_levels || (format == TextureFormat::depth32float && mip_count != 1))
            throw std::invalid_argument{"invalid mip count for texture dimensions or format"};
        const auto stride = format == TextureFormat::rgba32float ? sizeof(float4) : sizeof(float);
        std::size_t total = 0;
        for (std::uint32_t level = 0; level < mip_count; ++level) {
            const auto pixels = std::size_t(level_extent(width, level)) * level_extent(height, level);
            if (pixels > (std::vector<std::byte>{}.max_size() - total) / stride)
                throw std::length_error{"texture mip chain exceeds the storage limit"};
            total += pixels * stride;
        }
        return total;
    }
    static constexpr std::uint32_t level_extent(std::uint32_t size, std::uint32_t level) noexcept {
        return !size ? 0u : std::max(1u, size >> std::min(level, 31u));
    }
};

struct BufferState : ResourceState {
  private:
    // Published once, after initialization has completed. Semantic components
    // exclude vector/matrix ABI padding and never require a device readback.
    bool _immutable{};
    bool _has_immutable_contents{};
    std::vector<std::uint32_t> _immutable_words;
    friend class ::runes::Device;

  public:
    runes::Type type{};
    std::size_t element_size{0};
    std::size_t count{0};
    BufferUsage usage{BufferUsage::ordinary};
    [[nodiscard]] std::size_t size_bytes() const noexcept { return element_size * count; }
    [[nodiscard]] bool is_immutable() const noexcept { return _immutable; }
    [[nodiscard]] bool has_immutable_contents() const noexcept { return _has_immutable_contents; }
    [[nodiscard]] std::span<const std::uint32_t> immutable_words() const noexcept { return _immutable_words; }
};

struct TextureState : ResourceState {
    // Only table bindings contain children, retained until all commands complete.
    std::vector<std::shared_ptr<TextureState>> table;
    runes::Type type{};
    std::uint32_t width{0};
    std::uint32_t height{0};
    TextureFormat format{TextureFormat::rgba32float};
    std::uint32_t mip_count{1};
    [[nodiscard]] std::uint32_t level_width(std::uint32_t level) const noexcept {
        return TextureDesc::level_extent(width, level);
    }
    [[nodiscard]] std::uint32_t level_height(std::uint32_t level) const noexcept {
        return TextureDesc::level_extent(height, level);
    }
    [[nodiscard]] std::size_t level_offset(std::uint32_t level) const noexcept {
        std::size_t offset = 0;
        for (std::uint32_t i = 0; i < level; ++i) offset += size_bytes(i);
        return offset;
    }
    [[nodiscard]] std::size_t size_bytes(std::uint32_t level = 0) const noexcept {
        return static_cast<std::size_t>(level_width(level)) * level_height(level) *
               (format == TextureFormat::rgba32float ? sizeof(float4) : sizeof(float));
    }
};

enum class Filter : std::uint8_t { nearest, linear };
enum class AddressMode : std::uint8_t { clamp_to_edge, repeat };

struct SamplerState : ResourceState {
    Filter filter{Filter::nearest}, mip_filter{Filter::nearest};
    AddressMode address_u{AddressMode::clamp_to_edge};
    AddressMode address_v{AddressMode::clamp_to_edge};
};

// Initialize semantic descriptors and ownership before exposing a resource.
// Internal native allocations may omit an owner until attached to a device.
void initialize_resource(BufferState &, BufferDesc, std::shared_ptr<DeviceImpl> owner = {});
void initialize_resource(TextureState &, TextureDesc, std::shared_ptr<DeviceImpl> owner = {});
void initialize_resource(SamplerState &, Filter, AddressMode u, AddressMode v, std::shared_ptr<DeviceImpl> owner = {});

struct AccelerationStructureState : ResourceState {
    enum class Kind : std::uint8_t { triangles, instances, curves };
    Kind kind{Kind::triangles};
    // Immutable instance structures retain every referenced geometry structure.
    std::vector<std::shared_ptr<AccelerationStructureState>> children;
};

struct ResourceBinding {
    runes::ParameterKind kind{runes::ParameterKind::buffer};
    std::shared_ptr<BufferState> buffer;
    std::shared_ptr<TextureState> texture;
    std::shared_ptr<SamplerState> sampler;
    std::shared_ptr<AccelerationStructureState> acceleration_structure;
    // Dispatch constants own their canonical word representation, including
    // 32-bit boolean lanes. They have no device or resource identity.
    std::vector<std::byte> value;
    runes::Type value_type{};
};

// Synchronous convenience transfers are submitted to the owning device's default stream.
[[nodiscard]] std::expected<void, Error> upload_buffer(const std::shared_ptr<BufferState> &, std::span<const std::byte>,
                                                       std::size_t offset = 0);
[[nodiscard]] std::expected<void, Error> upload_buffer(const std::shared_ptr<BufferState> &, std::vector<std::byte>,
                                                      std::size_t offset = 0);
[[nodiscard]] std::expected<std::vector<std::byte>, Error> download_buffer(const std::shared_ptr<BufferState> &,
                                                                           std::size_t offset, std::size_t size);
[[nodiscard]] std::expected<void, Error> upload_texture(const std::shared_ptr<TextureState> &,
                                                        std::span<const std::byte>, std::uint32_t level = 0);
[[nodiscard]] std::expected<std::vector<std::byte>, Error> download_texture(const std::shared_ptr<TextureState> &,
                                                                            std::uint32_t level = 0);

} // namespace rhi

} // namespace runes
