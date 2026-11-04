#include <runes/runtime/device.hpp>

namespace runes {
std::expected<Submission, Error> Device::submit(CommandEncoder encoder) const {
    auto stream = default_stream();
    if (!stream) {
        return std::unexpected(stream.error());
    }
    return stream->submit(std::move(encoder));
}

std::expected<Stream, Error> Device::create_stream() const {
    if (!_impl) {
        return std::unexpected(
            Error{.code = ErrorCode::backend_unavailable, .message = "cannot create a stream on an invalid device"});
    }
    auto stream = _impl->create_stream();
    if (!stream) {
        return std::unexpected(stream.error());
    }
    return Stream{_impl, std::move(*stream)};
}

std::expected<Stream, Error> Device::default_stream() const {
    if (!_impl) {
        return std::unexpected(Error{.code = ErrorCode::backend_unavailable, .message = "invalid device"});
    }
    auto stream = _impl->default_stream();
    if (!stream) {
        return std::unexpected(stream.error());
    }
    return Stream{_impl, std::move(*stream)};
}

} // namespace runes
