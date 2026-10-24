#pragma once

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
#include <runes/runtime/rhi/device_info.hpp>

namespace runes {

class Device;
enum class BufferUsage : std::uint8_t { ordinary, acceleration_build_input };
enum class BufferInitialization : std::uint8_t { zero, uninitialized };
// Immutability controls writes. Retaining contents for compilation is a
// separate policy; opaque storage never keeps a host fact mirror.
enum class ImmutableBufferPolicy : std::uint8_t { bounded_facts, opaque };
inline constexpr std::size_t immutable_buffer_fact_limit = 64 * 1024;

namespace detail {

struct ResourceState {
    std::shared_ptr<DeviceImpl> owner;
    DeviceId device_id{0};
    mutable std::mutex mutex;
    virtual ~ResourceState() = default;
    [[nodiscard]] virtual void *native_handle() const noexcept { return nullptr; }
};

struct BufferDesc {
    ir::Type type{};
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
    ir::Type type{};
    std::size_t element_size{0};
    std::size_t count{0};
    BufferUsage usage{BufferUsage::ordinary};
    [[nodiscard]] std::size_t size_bytes() const noexcept { return element_size * count; }
    [[nodiscard]] bool is_immutable() const noexcept { return _immutable; }
    [[nodiscard]] bool has_immutable_contents() const noexcept { return _has_immutable_contents; }
    [[nodiscard]] std::span<const std::uint32_t> immutable_words() const noexcept { return _immutable_words; }
};

struct TextureState : ResourceState {
    ir::Type type{};
    std::uint32_t width{0};
    std::uint32_t height{0};
    TextureFormat format{TextureFormat::rgba32float};
    [[nodiscard]] std::size_t size_bytes() const noexcept {
        return static_cast<std::size_t>(width) * height *
               (format == TextureFormat::rgba32float ? sizeof(float4) : sizeof(float));
    }
};

enum class Filter : std::uint8_t { nearest, linear };
enum class AddressMode : std::uint8_t { clamp_to_edge, repeat };

struct SamplerState : ResourceState {
    Filter filter{Filter::nearest};
    AddressMode address_u{AddressMode::clamp_to_edge};
    AddressMode address_v{AddressMode::clamp_to_edge};
};

// Initialize semantic descriptors and ownership before exposing a resource.
// Internal native allocations may omit an owner until attached to a device.
void initialize_resource(BufferState &, BufferDesc, std::shared_ptr<DeviceImpl> owner = {});
void initialize_resource(TextureState &, TextureDesc, std::shared_ptr<DeviceImpl> owner = {});
void initialize_resource(SamplerState &, Filter, AddressMode u, AddressMode v, std::shared_ptr<DeviceImpl> owner = {});

struct AccelerationStructureState : ResourceState {
    enum class Kind : std::uint8_t { triangles, instances };
    Kind kind{Kind::triangles};
    // Immutable instance structures retain every referenced triangle structure.
    std::vector<std::shared_ptr<AccelerationStructureState>> children;
};

struct ResourceBinding {
    ir::ParameterKind kind{ir::ParameterKind::buffer};
    std::shared_ptr<BufferState> buffer;
    std::shared_ptr<TextureState> texture;
    std::shared_ptr<SamplerState> sampler;
    std::shared_ptr<AccelerationStructureState> acceleration_structure;
};

// Synchronous convenience transfers are submitted to the owning device's default stream.
[[nodiscard]] std::expected<void, Error> upload_buffer(const std::shared_ptr<BufferState> &, std::span<const std::byte>,
                                                       std::size_t offset = 0);
[[nodiscard]] std::expected<void, Error> upload_buffer(const std::shared_ptr<BufferState> &, std::vector<std::byte>,
                                                      std::size_t offset = 0);
[[nodiscard]] std::expected<std::vector<std::byte>, Error> download_buffer(const std::shared_ptr<BufferState> &,
                                                                           std::size_t offset, std::size_t size);
[[nodiscard]] std::expected<void, Error> upload_texture(const std::shared_ptr<TextureState> &,
                                                        std::span<const std::byte>);
[[nodiscard]] std::expected<std::vector<std::byte>, Error> download_texture(const std::shared_ptr<TextureState> &);

} // namespace detail

} // namespace runes
