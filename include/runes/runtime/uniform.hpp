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

template <DataType T> class UniformValue {
    static_assert(!std::is_array_v<T>, "resource root arrays use std::array; C arrays are supported as fields");

  private:
    std::shared_ptr<detail::BufferState> _state;
    explicit UniformValue(std::shared_ptr<detail::BufferState> state) : _state{std::move(state)} {}
    friend class Device;

  public:
    using value_type = T;
    UniformValue() = default;

    [[nodiscard]] detail::CapturedUniform<T> operator->() const { return detail::CapturedUniform<T>{binding()}; }
    [[nodiscard]] operator dsl::Uniform<T>() const {
        return detail::capture_uniform<T>(binding(), SourceLocation::current());
    }

    [[nodiscard]] std::expected<void, Error>
    update(const T &value, const std::source_location &where = std::source_location::current()) {
        detail::reject_host_access_during_recording("uniform", where);
        if (!_state) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "cannot update an empty uniform"});
        }
        auto bytes = detail::pack_storage(std::span{&value, 1});
        return detail::upload_buffer(_state, std::move(bytes));
    }

    [[nodiscard]] std::expected<T, Error>
    read(const std::source_location &where = std::source_location::current()) const {
        detail::reject_host_access_during_recording("uniform", where);
        if (!_state) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "cannot read an empty uniform"});
        }
        T value{};
        auto bytes = detail::download_buffer(_state, 0, detail::storage_stride<T>);
        if (!bytes) {
            return std::unexpected(bytes.error());
        }
        detail::unpack_storage<T>(*bytes, std::span{&value, 1});
        return value;
    }

    [[nodiscard]] detail::ResourceBinding binding() const noexcept {
        return detail::ResourceBinding{.kind = runes::ParameterKind::uniform, .buffer = _state};
    }
};

} // namespace runes
