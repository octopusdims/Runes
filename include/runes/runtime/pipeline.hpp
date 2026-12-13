#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
#include <runes/dsl/kernel.hpp>
#include <runes/runtime/kernel.hpp>
#include <runes/dsl/callable.hpp>
#include <runes/runtime/binding.hpp>
#include <runes/runtime/resource_set.hpp>
#include <runes/dsl/resource_kernel.hpp>
#include <runes/runtime/rhi/pipeline.hpp>

namespace runes {

class BoundKernel {
  private:
    std::shared_ptr<rhi::PipelineImpl> _pipeline;
    std::vector<rhi::ResourceBinding> _bindings;

    BoundKernel(std::shared_ptr<rhi::PipelineImpl> pipeline, std::vector<rhi::ResourceBinding> bindings)
        : _pipeline{std::move(pipeline)}, _bindings{std::move(bindings)} {}

    template <unsigned, typename> friend class ComputePipeline;
    template <unsigned, typename> friend class ResourceComputePipeline;
    friend class CommandEncoder;
    friend class DynamicPipeline;
};

class DynamicPipeline {
    template <typename> friend class UnboundShader;
    std::shared_ptr<rhi::PipelineImpl> _impl;
    std::vector<CaptureBinding> _captures;
    std::size_t _explicit_count{};
    DynamicPipeline(std::shared_ptr<rhi::PipelineImpl> impl, std::vector<CaptureBinding> captures, std::size_t count)
        : _impl{std::move(impl)}, _captures{std::move(captures)}, _explicit_count{count} {}
    friend class Device;

  public:
    DynamicPipeline() = default;
    [[nodiscard]] std::expected<BoundKernel, Error> bind(std::span<const rhi::ResourceBinding> bindings) const {
        if (!_impl || bindings.size() != _explicit_count)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "recorded pipeline resource count does not match its signature"});
        return BoundKernel{_impl, detail::merge_captured_bindings(
                                      std::vector<rhi::ResourceBinding>{bindings.begin(), bindings.end()}, _captures)};
    }
    [[nodiscard]] ThreadgroupSize block_size() const noexcept {
        return _impl ? _impl->block_size : ThreadgroupSize{0, 0, 0};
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
    template <typename> friend class UnboundShader;
    std::shared_ptr<rhi::PipelineImpl> _impl;
    std::vector<CaptureBinding> _captures;
    explicit ComputePipeline(std::shared_ptr<rhi::PipelineImpl> impl, std::vector<CaptureBinding> captures)
        : _impl{std::move(impl)}, _captures{std::move(captures)} {}
    friend class Device;

  public:
    static constexpr unsigned dimensions = Dimensions;

    ComputePipeline() = default;

    template <typename... Arguments>
        requires(sizeof...(Arguments) == sizeof...(Parameters) &&
                 (detail::binding_compatible_v<Parameters, Arguments> && ...))
    [[nodiscard]] BoundKernel operator()(Arguments &&...arguments) const {
        return BoundKernel{_impl, detail::merge_captured_bindings(detail::bind_arguments(arguments...), _captures)};
    }

    [[nodiscard]] ThreadgroupSize block_size() const noexcept {
        return _impl ? _impl->block_size : ThreadgroupSize{0, 0, 0};
    }
    [[nodiscard]] std::string_view generated_source() const noexcept {
        return _impl ? std::string_view{_impl->generated_source} : std::string_view{};
    }
    [[nodiscard]] std::shared_ptr<const ir::Function> prepared_ir() const noexcept {
        return _impl ? _impl->function : nullptr;
    }
};

template <typename... P> using Shader1D = ComputePipeline<1, std::tuple<P...>>;
template <typename... P> using Shader2D = ComputePipeline<2, std::tuple<P...>>;
template <typename... P> using Shader3D = ComputePipeline<3, std::tuple<P...>>;

template<unsigned Dimensions, typename Contract>
class ResourceComputePipeline {
    template <typename> friend class UnboundShader;
    std::shared_ptr<rhi::PipelineImpl> _impl;
    std::vector<CaptureBinding> _captures;
    ResourceComputePipeline(std::shared_ptr<rhi::PipelineImpl> impl, std::vector<CaptureBinding> captures)
        : _impl{std::move(impl)}, _captures{std::move(captures)} {}
    friend class Device;
  public:
    static constexpr unsigned dimensions = Dimensions;
    using resource_contract = Contract;
    ResourceComputePipeline() = default;
    [[nodiscard]] BoundKernel bind(ResourceSet<Contract> resources) const {
        return BoundKernel{_impl, detail::merge_captured_bindings(std::move(resources).take_bindings(), _captures)};
    }
    [[nodiscard]] BoundKernel operator()(ResourceSet<Contract> resources) const { return bind(std::move(resources)); }
    [[nodiscard]] ThreadgroupSize block_size() const noexcept {
        return _impl ? _impl->block_size : ThreadgroupSize{0, 0, 0};
    }
    [[nodiscard]] std::string_view generated_source() const noexcept {
        return _impl ? std::string_view{_impl->generated_source} : std::string_view{};
    }
    [[nodiscard]] std::shared_ptr<const ir::Function> prepared_ir() const noexcept {
        return _impl ? _impl->function : nullptr;
    }
};
} // namespace runes
