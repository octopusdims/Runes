#include <runes/runtime/rhi/device_interface.hpp>
#include <stdexcept>

namespace runes::detail {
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
    state.type = desc.format == TextureFormat::rgba32float ? ir::type_of<float4>() : ir::type_of<float>();
    state.width = desc.width;
    state.height = desc.height;
    state.format = desc.format;
}
void initialize_resource(SamplerState &state, Filter filter, AddressMode u, AddressMode v,
                         std::shared_ptr<DeviceImpl> owner) {
    initialize_owner(state, std::move(owner));
    state.filter = filter;
    state.address_u = u;
    state.address_v = v;
}
} // namespace runes::detail
