#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
#include <runes/compute/kernel.hpp>
#include <runes/compute/recorded_kernel.hpp>
#include <runes/dsl/callable.hpp>
#include <runes/runtime/detail/binding.hpp>
#include <runes/runtime/rhi/pipeline.hpp>

namespace runes {

class BoundKernel {
  private:
    std::shared_ptr<detail::PipelineImpl> _pipeline;
    std::vector<detail::ResourceBinding> _bindings;

    BoundKernel(std::shared_ptr<detail::PipelineImpl> pipeline, std::vector<detail::ResourceBinding> bindings)
        : _pipeline{std::move(pipeline)}, _bindings{std::move(bindings)} {}

    template <unsigned, typename> friend class ComputePipeline;
    friend class CommandEncoder;
    friend class RecordedPipeline;
};

class RecordedPipeline {
    std::shared_ptr<detail::PipelineImpl> _impl;
    std::vector<ir::CapturedResource> _captures;
    std::size_t _explicit_count{};
    RecordedPipeline(std::shared_ptr<detail::PipelineImpl> impl, std::vector<ir::CapturedResource> captures,
                     std::size_t count)
        : _impl{std::move(impl)}, _captures{std::move(captures)}, _explicit_count{count} {}
    friend class Device;

  public:
    RecordedPipeline() = default;
    [[nodiscard]] std::expected<BoundKernel, Error> bind(std::span<const detail::ResourceBinding> bindings) const {
        if (!_impl || bindings.size() != _explicit_count)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "recorded pipeline resource count does not match its signature"});
        return BoundKernel{_impl,
                           detail::merge_captured_bindings(
                               std::vector<detail::ResourceBinding>{bindings.begin(), bindings.end()}, _captures)};
    }
    [[nodiscard]] std::string_view generated_source() const noexcept {
        return _impl ? std::string_view{_impl->generated_source} : std::string_view{};
    }
    [[nodiscard]] std::shared_ptr<const ir::Function> prepared_ir() const noexcept {
        return _impl ? _impl->function : nullptr;
    }
    [[nodiscard]] bool uses_native_tile_matmul() const noexcept { return _impl && _impl->native_tile_matmul; }
};

template <unsigned Dimensions, typename ParameterTuple> class ComputePipeline;

template <unsigned Dimensions, typename... Parameters> class ComputePipeline<Dimensions, std::tuple<Parameters...>> {
  private:
    std::shared_ptr<detail::PipelineImpl> _impl;
    std::vector<ir::CapturedResource> _captures;
    explicit ComputePipeline(std::shared_ptr<detail::PipelineImpl> impl, std::vector<ir::CapturedResource> captures)
        : _impl{std::move(impl)}, _captures{std::move(captures)} {}
    friend class Device;

  public:
    static constexpr unsigned dimensions = Dimensions;

    ComputePipeline() = default;

    template <typename... Arguments>
        requires(sizeof...(Arguments) == sizeof...(Parameters) &&
                 (detail::binding_compatible_v<Parameters, Arguments> && ...))
    [[nodiscard]] BoundKernel operator()(Arguments &&...arguments) const {
        return BoundKernel{_impl, detail::merge_captured_bindings({arguments.binding()...}, _captures)};
    }

    [[nodiscard]] std::string_view generated_source() const noexcept {
        return _impl ? std::string_view{_impl->generated_source} : std::string_view{};
    }
    [[nodiscard]] std::shared_ptr<const ir::Function> prepared_ir() const noexcept {
        return _impl ? _impl->function : nullptr;
    }
};

} // namespace runes
