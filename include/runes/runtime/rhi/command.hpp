#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <string>
#include <variant>
#include <vector>

#include <runes/runtime/rhi/pipeline.hpp>
#include <runes/runtime/rhi/resource.hpp>
#include <runes/runtime/rhi/completion.hpp>

namespace runes::rhi {

struct DispatchCommand {
    std::shared_ptr<PipelineImpl> pipeline;
    std::vector<ResourceBinding> bindings;
    DispatchSize dispatch;
};

struct BufferCopyCommand {
    std::shared_ptr<BufferState> source;
    std::shared_ptr<BufferState> target;
    std::size_t source_offset{0};
    std::size_t target_offset{0};
    std::size_t count{0};
};

struct BufferUploadCommand {
    std::shared_ptr<BufferState> target;
    std::size_t offset{0};
    std::vector<std::byte> data;
};

struct BufferDownloadCommand {
    std::shared_ptr<BufferState> source;
    std::size_t offset{0};
    std::shared_ptr<ReadbackState> result;
};

struct TextureUploadCommand {
    std::shared_ptr<TextureState> target;
    std::vector<std::byte> data;
    std::uint32_t level{};
};

struct TextureDownloadCommand {
    std::shared_ptr<TextureState> source;
    std::shared_ptr<ReadbackState> result;
    std::uint32_t level{};
};

enum class PipelineStage : std::uint8_t { transfer, compute, graphics, acceleration_build };

struct ResourceUsage {
    std::shared_ptr<ResourceState> resource;
    runes::ResourceAccess access{runes::ResourceAccess::read};
    PipelineStage stage{PipelineStage::compute};
};

struct ResourceDependency {
    std::size_t before{0};
    std::size_t after{0};
    std::shared_ptr<ResourceState> resource;
    runes::ResourceAccess source_access{runes::ResourceAccess::read};
    runes::ResourceAccess target_access{runes::ResourceAccess::read};
    PipelineStage source_stage{PipelineStage::compute};
    PipelineStage target_stage{PipelineStage::compute};
};

// Optional modules encode into the backend's existing command buffer and synchronization scope.
struct NativeCommandContext {
    BackendKind backend{BackendKind::custom};
    DeviceId device_id{0};
    void *command_buffer{nullptr};
    std::span<void *const> wait_fences;
    void *signal_fence{nullptr};
    // Private encoder services for native extensions; never owned by the extension.
    void *backend_context{nullptr};
};

class ExtensionCommand {
  public:
    virtual ~ExtensionCommand() = default;
    [[nodiscard]] virtual std::vector<ResourceUsage> resource_usages() const = 0;
    [[nodiscard]] virtual std::expected<void, Error> validate(DeviceId device) const = 0;
    [[nodiscard]] virtual std::expected<void, Error> encode(const NativeCommandContext &) const = 0;
};

using RecordedCommand = std::variant<DispatchCommand, BufferCopyCommand, BufferUploadCommand, BufferDownloadCommand,
                                     TextureUploadCommand, TextureDownloadCommand, std::shared_ptr<ExtensionCommand>>;

struct ProfileRange {
    std::string name;
    std::size_t first{}, end{}; // Half-open command range. Zero end denotes an open scope.
};

struct CommandList {
    std::vector<RecordedCommand> commands;
    std::vector<std::vector<ResourceUsage>> usages;
    std::vector<ResourceDependency> dependencies;
    std::vector<std::shared_ptr<Completion>> waits;
    std::vector<ProfileRange> profile_ranges;
    void initialize_profile(Completion &completion) const {
        completion.profile_data.dependency_count = dependencies.size();
        for (const auto &command : commands)
            completion.profile_data.dispatch_count += std::holds_alternative<DispatchCommand>(command);
    }
};

[[nodiscard]] std::vector<ResourceUsage> command_usages(const RecordedCommand &command);
void build_dependencies(CommandList &list);
[[nodiscard]] std::expected<void, Error> validate_commands(const CommandList &list, DeviceId device,
                                                           const DeviceCapabilities &capabilities);

} // namespace runes::rhi
