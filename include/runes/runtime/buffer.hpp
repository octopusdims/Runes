#pragma once

#include <runes/runtime/detail/capture.hpp>
#include <runes/detail/data_io.hpp>
#include <cstddef>
#include <cstring>
#include <expected>
#include <memory>
#include <mutex>
#include <source_location>
#include <span>
#include <utility>
#include <vector>

#include <runes/runtime/detail/buffer_capture.hpp>

namespace runes {

namespace detail {
struct InteropAccess;
}

// Immutable storage is initialized at creation and cannot be converted to a
// mutable Buffer or write-capable shader argument. Copies retain the storage.
template <DataType T> class ImmutableBuffer {
    static_assert(!std::is_array_v<T>, "resource root arrays use std::array; C arrays are supported as fields");
    static_assert(runes::type_of<T>().scalar != runes::ScalarKind::bool_, "bool buffer elements are unsupported");
    std::shared_ptr<detail::BufferState> _state;
    explicit ImmutableBuffer(std::shared_ptr<detail::BufferState> state) : _state{std::move(state)} {}
    friend class Device;

  public:
    using value_type = T;
    ImmutableBuffer() = default;
    [[nodiscard]] detail::CapturedBuffer<T, false> operator->() const {
        return detail::CapturedBuffer<T, false>{binding()};
    }
    [[nodiscard]] operator dsl::BufferArg<T, runes::ResourceAccess::read>() const {
        return detail::capture_buffer<T, runes::ResourceAccess::read>(binding(), SourceLocation::current());
    }
    [[nodiscard]] std::size_t size() const noexcept { return _state ? _state->count : 0u; }
    [[nodiscard]] bool empty() const noexcept { return size() == 0; }
    [[nodiscard]] const std::shared_ptr<detail::BufferState> &state() const noexcept { return _state; }
    [[nodiscard]] detail::ResourceBinding binding() const noexcept {
        return detail::ResourceBinding{.kind = runes::ParameterKind::buffer, .buffer = _state};
    }
    [[nodiscard]] std::expected<std::vector<T>, Error>
    download(const std::source_location &where = std::source_location::current()) const {
        detail::reject_host_access_during_recording("buffer", where);
        if (!_state)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "cannot download from an empty immutable buffer handle"});
        std::vector<T> result(_state->count);
        auto bytes = detail::download_buffer(_state, 0, _state->size_bytes());
        if (!bytes) return std::unexpected(bytes.error());
        detail::unpack_storage<T>(*bytes, result);
        return result;
    }
    [[nodiscard]] std::expected<T, Error>
    download_at(std::size_t index, const std::source_location &where = std::source_location::current()) const {
        detail::reject_host_access_during_recording("buffer", where);
        if (!_state || index >= _state->count)
            return std::unexpected(
                Error{.code = ErrorCode::out_of_bounds, .message = "immutable buffer download index is out of bounds"});
        auto bytes = detail::download_buffer(_state, index * detail::storage_stride<T>, detail::storage_stride<T>);
        if (!bytes) return std::unexpected(bytes.error());
        T result{};
        detail::unpack_storage<T>(*bytes, std::span{&result, 1});
        return result;
    }
};

template <DataType T> class Buffer {
    static_assert(!std::is_array_v<T>, "resource root arrays use std::array; C arrays are supported as fields");

  private:
    static_assert(runes::type_of<T>().scalar != runes::ScalarKind::bool_,
                  "bool buffer elements are deferred beyond Runes v0.1");
    std::shared_ptr<detail::BufferState> _state;

    explicit Buffer(std::shared_ptr<detail::BufferState> state) : _state{std::move(state)} {}
    friend class Device;
    friend struct detail::InteropAccess;

  public:
    using value_type = T;

    Buffer() = default;

    [[nodiscard]] detail::CapturedBuffer<T> operator->() const { return detail::CapturedBuffer<T>{binding()}; }
    template <runes::ResourceAccess Access> [[nodiscard]] operator dsl::BufferArg<T, Access>() const {
        return detail::capture_buffer<T, Access>(binding(), SourceLocation::current());
    }

    [[nodiscard]] std::size_t size(const std::source_location &where = std::source_location::current()) const {
        (void)where;
        return _state ? _state->count : 0u;
    }
    [[nodiscard]] bool empty(const std::source_location &where = std::source_location::current()) const {
        return size(where) == 0u;
    }

    [[nodiscard]] std::expected<void, Error>
    upload(std::span<const T> values, const std::source_location &where = std::source_location::current()) {
        detail::reject_host_access_during_recording("buffer", where);
        if (!_state || values.size() != _state->count) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "buffer upload size does not match allocation"});
        }
        auto bytes = detail::pack_storage(values);
        return detail::upload_buffer(_state, std::move(bytes));
    }

    [[nodiscard]] std::expected<void, Error>
    upload(std::span<T> values, const std::source_location &where = std::source_location::current()) {
        return upload(std::span<const T>{values.data(), values.size()}, where);
    }

    [[nodiscard]] std::expected<std::vector<T>, Error>
    download(const std::source_location &where = std::source_location::current()) const {
        detail::reject_host_access_during_recording("buffer", where);
        if (!_state) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "cannot download from an empty buffer handle"});
        }
        std::vector<T> result(_state->count);
        auto bytes = detail::download_buffer(_state, 0, _state->size_bytes());
        if (!bytes) {
            return std::unexpected(bytes.error());
        }
        detail::unpack_storage<T>(*bytes, result);
        return result;
    }

    [[nodiscard]] std::expected<T, Error>
    download_at(std::size_t index, const std::source_location &where = std::source_location::current()) const {
        detail::reject_host_access_during_recording("buffer", where);
        if (!_state || index >= _state->count) {
            return std::unexpected(
                Error{.code = ErrorCode::out_of_bounds, .message = "buffer download index is out of bounds"});
        }
        T value{};
        auto bytes = detail::download_buffer(_state, index * detail::storage_stride<T>, detail::storage_stride<T>);
        if (!bytes) {
            return std::unexpected(bytes.error());
        }
        detail::unpack_storage<T>(*bytes, std::span{&value, 1});
        return value;
    }

    [[nodiscard]] std::expected<void, Error>
    upload_at(std::size_t index, const T &value, const std::source_location &where = std::source_location::current()) {
        detail::reject_host_access_during_recording("buffer", where);
        if (!_state || index >= _state->count) {
            return std::unexpected(
                Error{.code = ErrorCode::out_of_bounds, .message = "buffer upload index is out of bounds"});
        }
        auto bytes = detail::pack_storage(std::span{&value, 1});
        return detail::upload_buffer(_state, std::move(bytes), index * detail::storage_stride<T>);
    }

    [[nodiscard]] const std::shared_ptr<detail::BufferState> &state() const noexcept { return _state; }

    [[nodiscard]] detail::ResourceBinding binding() const noexcept {
        return detail::ResourceBinding{.kind = runes::ParameterKind::buffer, .buffer = _state};
    }
};

} // namespace runes
