#include <runes/runtime/rhi/device_interface.hpp>
#include <stdexcept>

namespace runes::rhi {
namespace {
void initialize_owner(ResourceState &state, std::shared_ptr<DeviceImpl> owner) {
    state.device_id = owner ? owner->device_id() : 0;
    state.owner = std::move(owner);
}
} // namespace
void initialize_resource(BufferState &state, BufferDesc desc, std::shared_ptr<DeviceImpl> owner) {
    if (state.is_immutable()) throw std::logic_error{"cannot reinitialize immutable buffer storage"};
    initialize_owner(state, std::move(owner));
    state.type = desc.type;
    state.element_size = desc.element_size;
    state.count = desc.count;
    state.usage = desc.usage;
}
void initialize_resource(TextureState &state, TextureDesc desc, std::shared_ptr<DeviceImpl> owner) {
    initialize_owner(state, std::move(owner));
    state.type = desc.format == TextureFormat::rgba32float ? runes::type_of<float4>() : runes::type_of<float>();
    state.width = desc.width;
    state.height = desc.height;
    state.format = desc.format;
    state.mip_count = desc.mip_count;
}
void initialize_resource(SamplerState &state, Filter filter, AddressMode u, AddressMode v,
                         std::shared_ptr<DeviceImpl> owner) {
    initialize_owner(state, std::move(owner));
    state.filter = filter;
    state.address_u = u;
    state.address_v = v;
}

namespace {
Error invalid(std::string message) { return Error{.code = ErrorCode::invalid_binding, .message = std::move(message)}; }

} // namespace
namespace {
std::expected<void, Error> transfer(const std::shared_ptr<ResourceState> &resource, RecordedCommand command) {
    if (!resource || !resource->owner) {
        return std::unexpected(invalid("empty resource"));
    }
    auto stream = resource->owner->default_stream();
    if (!stream) {
        return std::unexpected(stream.error());
    }
    CommandList list;
    list.commands.push_back(std::move(command));
    auto completion = submit_commands(resource->owner, *stream, std::move(list));
    if (!completion) {
        return std::unexpected(completion.error());
    }
    return (*completion)->wait();
}
} // namespace

std::expected<void, Error> upload_buffer(const std::shared_ptr<BufferState> &state, std::span<const std::byte> data,
                                         std::size_t offset) {
    return upload_buffer(state, std::vector<std::byte>{data.begin(), data.end()}, offset);
}

std::expected<void, Error> upload_buffer(const std::shared_ptr<BufferState> &state, std::vector<std::byte> data,
                                         std::size_t offset) {
    return transfer(state, BufferUploadCommand{state, offset, std::move(data)});
}

std::expected<std::vector<std::byte>, Error> download_buffer(const std::shared_ptr<BufferState> &state,
                                                             std::size_t offset, std::size_t size) {
    auto result = std::make_shared<ReadbackState>();
    result->bytes.resize(size);
    if (auto status = transfer(state, BufferDownloadCommand{state, offset, result}); !status) {
        return std::unexpected(status.error());
    }
    return std::move(result->bytes);
}

std::expected<void, Error> upload_texture(const std::shared_ptr<TextureState> &state, std::span<const std::byte> data, std::uint32_t level) {
    return transfer(state, TextureUploadCommand{state, {data.begin(), data.end()}, level});
}

std::expected<std::vector<std::byte>, Error> download_texture(const std::shared_ptr<TextureState> &state, std::uint32_t level) {
    if (!state || level >= state->mip_count) {
        return std::unexpected(invalid("empty texture"));
    }
    auto result = std::make_shared<ReadbackState>();
    result->bytes.resize(state->size_bytes(level));
    if (auto status = transfer(state, TextureDownloadCommand{state, result, level}); !status) {
        return std::unexpected(status.error());
    }
    return std::move(result->bytes);
}

} // namespace runes::rhi
