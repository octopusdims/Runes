#include "resource.hpp"

namespace runes::interpreter::detail {
namespace {
Error wrong_resource() {
    return {.code = ErrorCode::invalid_binding, .message = "resource has no interpreter storage"};
}
}
std::expected<std::span<std::byte>, Error> storage(rhi::BufferState &resource) {
    if (auto *buffer = dynamic_cast<CpuBuffer *>(&resource)) return buffer->bytes();
    return std::unexpected(wrong_resource());
}
std::expected<std::span<std::byte>, Error> storage(rhi::TextureState &resource) {
    if (auto *texture = dynamic_cast<CpuTexture *>(&resource)) return texture->bytes();
    return std::unexpected(wrong_resource());
}
std::expected<std::vector<BindingView>, Error> resolve_bindings(const std::vector<rhi::ResourceBinding> &bindings) {
    std::vector<BindingView> result;
    result.reserve(bindings.size());
    for (const auto &binding : bindings) {
        BindingView view;
        view.value = binding.value;
        if (binding.buffer) {
            auto bytes = storage(*binding.buffer);
            if (!bytes) return std::unexpected(bytes.error());
            view.buffer = BufferView{*bytes, binding.buffer->element_size, binding.buffer->count, &binding.buffer->mutex};
        }
        if (binding.texture) {
            auto resolve = [](rhi::TextureState &t) -> std::expected<TextureView, Error> {
                auto bytes = storage(t);
                if (!bytes) return std::unexpected(bytes.error());
                return TextureView{*bytes, t.width, t.height, t.mip_count, &t.mutex};
            };
            if (binding.texture->table.empty()) {
                auto t = resolve(*binding.texture);
                if (!t) return std::unexpected(t.error());
                view.texture = *t;
            } else {
                view.table.reserve(binding.texture->table.size());
                for (auto &image : binding.texture->table) {
                    auto t = resolve(*image);
                    if (!t) return std::unexpected(t.error());
                    view.table.push_back(*t);
                }
            }
        }
        if (binding.sampler) view.sampler = SamplerView{binding.sampler->filter, binding.sampler->mip_filter,
            binding.sampler->address_u, binding.sampler->address_v};
        if (binding.acceleration_structure) return std::unexpected(wrong_resource());
        result.push_back(std::move(view));
    }
    return result;
}
} // namespace runes::interpreter::detail
