#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <unordered_map>
#include <utility>
#include <vector>

#include <runes/error.hpp>
#include <runes/runtime/rhi/command.hpp>
#include <runes/runtime/pipeline.hpp>
#include <runes/runtime/readback.hpp>

namespace runes {

namespace detail {
struct InteropAccess;
}

class Swapchain;
class Event;

class CommandEncoder {
  private:
    detail::CommandList _list;
    bool _finished{false};
    friend class Device;
    friend class Stream;
    friend struct detail::InteropAccess;

    void record(detail::RecordedCommand command);

  public:
    CommandEncoder() = default;
    CommandEncoder(const CommandEncoder &) = delete;
    CommandEncoder &operator=(const CommandEncoder &) = delete;
    CommandEncoder(CommandEncoder &&other) noexcept
        : _list{std::move(other._list)}, _finished{std::exchange(other._finished, true)} {}
    CommandEncoder &operator=(CommandEncoder &&other) noexcept {
        if (this != &other) {
            _list = std::move(other._list);
            _finished = std::exchange(other._finished, true);
        }
        return *this;
    }

    // Adds a dependency for the entire submission, regardless of recording order.
    // Recording a wait neither submits work nor blocks the calling thread.
    [[nodiscard]] std::expected<void, Error> wait(const Event &event);

    // Records a texture read in this stream's dependency graph. False means no
    // drawable is available: discard this frame's encoder and retry on a later UI tick.
    [[nodiscard]] std::expected<bool, Error> present(const Swapchain &swapchain, const Texture2D<float4> &image);

    [[nodiscard]] std::expected<void, Error> dispatch(BoundKernel kernel, DispatchSize size,
                                                      ThreadgroupSize group = ThreadgroupSize{64u, 1u, 1u});

    [[nodiscard]] std::expected<void, Error> dispatch(BoundKernel kernel, std::uint32_t count,
                                                      std::uint32_t group_size = 64u) {
        return dispatch(std::move(kernel), DispatchSize::one(count), ThreadgroupSize::one(group_size));
    }

    template <DataType T, typename Source>
        requires(std::same_as<Source, Buffer<T>> || std::same_as<Source, ImmutableBuffer<T>>)
    [[nodiscard]] std::expected<void, Error> copy(const Source &source, Buffer<T> &target, std::size_t count,
                                                  std::size_t source_offset = 0u, std::size_t target_offset = 0u) {
        if (_finished) {
            return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                         .message = "cannot record into an encoder after submission"});
        }
        if (!source.state() || !target.state()) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "copy requires two valid buffers"});
        }
        if (count == 0u) {
            return {};
        }
        if (source_offset > source.size() || count > source.size() - source_offset || target_offset > target.size() ||
            count > target.size() - target_offset) {
            return std::unexpected(
                Error{.code = ErrorCode::out_of_bounds, .message = "buffer copy range is out of bounds"});
        }
        if (source.state() == target.state()) {
            const auto source_end = source_offset + count;
            const auto target_end = target_offset + count;
            if (source_offset < target_end && target_offset < source_end && source_offset != target_offset) {
                return std::unexpected(Error{
                    .code = ErrorCode::invalid_control_flow,
                    .message = "overlapping in-place buffer copies have undefined GPU ordering",
                });
            }
        }
        record(detail::BufferCopyCommand{
            .source = source.state(),
            .target = target.state(),
            .source_offset = source_offset,
            .target_offset = target_offset,
            .count = count,
        });
        return {};
    }

    template <DataType T>
    [[nodiscard]] std::expected<void, Error> upload(Buffer<T> &target, std::span<const std::type_identity_t<T>> values,
                                                    std::size_t offset = 0) {
        if (_finished || !target.state()) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "upload requires an open encoder and valid buffer"});
        }
        if (offset > target.size() || values.size() > target.size() - offset) {
            return std::unexpected(
                Error{.code = ErrorCode::out_of_bounds, .message = "buffer upload range is out of bounds"});
        }
        auto bytes = detail::pack_storage(values);
        record(detail::BufferUploadCommand{target.state(), offset * detail::storage_stride<T>, std::move(bytes)});
        return {};
    }

    template <DataType T> [[nodiscard]] std::expected<void, Error> update(UniformValue<T> &uniform, const T &value) {
        auto state = uniform.binding().buffer;
        if (_finished || !state) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "uniform update requires an open encoder and valid resource"});
        }
        auto bytes = detail::pack_storage(std::span{&value, 1});
        record(detail::BufferUploadCommand{std::move(state), 0, std::move(bytes)});
        return {};
    }

    template <DataType T> [[nodiscard]] std::expected<Readback<T>, Error> download(const Buffer<T> &source) {
        if (_finished || !source.state()) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "download requires an open encoder and valid buffer"});
        }
        auto result = std::make_shared<detail::ReadbackState>();
        result->bytes.resize(source.state()->size_bytes());
        record(detail::BufferDownloadCommand{source.state(), 0, result});
        return Readback<T>{std::move(result)};
    }

    template <DataType T> [[nodiscard]] std::expected<Readback<T>, Error> download(const ImmutableBuffer<T> &source) {
        if (_finished || !source.state())
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "download requires an open encoder and valid immutable buffer"});
        auto result = std::make_shared<detail::ReadbackState>();
        result->bytes.resize(source.state()->size_bytes());
        record(detail::BufferDownloadCommand{source.state(), 0, result});
        return Readback<T>{std::move(result)};
    }

    template <typename T>
    [[nodiscard]] std::expected<void, Error> upload(Texture2D<T> &target,
                                                    std::span<const std::type_identity_t<T>> pixels) {
        auto state = target.binding().texture;
        if (_finished || !state || pixels.size_bytes() != state->size_bytes()) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "texture upload size does not match extent"});
        }
        auto bytes = std::as_bytes(pixels);
        record(detail::TextureUploadCommand{state, {bytes.begin(), bytes.end()}});
        return {};
    }

    template <typename T> [[nodiscard]] std::expected<Readback<T>, Error> download(const Texture2D<T> &source) {
        auto state = source.binding().texture;
        if (_finished || !state) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "cannot download an empty texture"});
        }
        auto result = std::make_shared<detail::ReadbackState>();
        result->bytes.resize(state->size_bytes());
        record(detail::TextureDownloadCommand{state, result});
        return Readback<T>{std::move(result)};
    }

    [[nodiscard]] std::expected<void, Error> append_extension(std::shared_ptr<detail::ExtensionCommand> command) {
        if (_finished || !command) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "invalid extension command or finished encoder"});
        }
        record(std::move(command));
        return {};
    }

    [[nodiscard]] bool empty() const noexcept { return _list.commands.empty() && _list.waits.empty(); }
    [[nodiscard]] std::size_t dependency_count() const {
        detail::CommandList list;
        for (const auto &command : _list.commands) list.usages.push_back(detail::command_usages(command));
        detail::build_dependencies(list);
        return list.dependencies.size();
    }
};

} // namespace runes
