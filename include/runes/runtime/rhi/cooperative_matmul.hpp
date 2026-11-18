#pragma once

#include <runes/runtime/cooperative_matmul_types.hpp>
#include <runes/runtime/rhi/command.hpp>
#include <runes/runtime/rhi/device_extension.hpp>

namespace runes::rhi {
[[nodiscard]] std::expected<void, Error>
validate_cooperative_matmul_buffers(CooperativeMatmulDesc descriptor, DeviceId device,
                                    const std::shared_ptr<BufferState> &a, const std::shared_ptr<BufferState> &b,
                                    const std::shared_ptr<BufferState> &output);
class CooperativeMatmulImpl {
  public:
    DeviceId device_id{};
    CooperativeMatmulDesc descriptor;
    CooperativeMatmulSelection selection;
    std::string generated_source;
    virtual ~CooperativeMatmulImpl() = default;
    [[nodiscard]] virtual std::expected<std::shared_ptr<ExtensionCommand>, Error>
    command(std::shared_ptr<BufferState> a, std::shared_ptr<BufferState> b, std::shared_ptr<BufferState> output) = 0;
};

class CooperativeMatmulDeviceImpl : public DeviceExtension {
  public:
    static constexpr std::string_view extension_name = "runes.cooperative_matmul";
    [[nodiscard]] virtual std::expected<std::shared_ptr<CooperativeMatmulImpl>, Error>
    prepare(CooperativeMatmulDesc descriptor) = 0;
};
} // namespace runes::rhi
